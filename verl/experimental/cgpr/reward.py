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
"""Reference-free execution reward of the CGPR paper (Section 4.3, Table 5).

R(y) = w_exec * r_exec(y) + w_test * r_test(y) + w_static * r_static(y), with
    r_exec   in {0, 1}: the program runs without unhandled exceptions or time-outs,
    r_test   in [0, 1]: fraction of unit tests passed,
    r_static in [0, 1]: mypy + linter compliance (0 for programs that do not parse).

Besides the score, the reward returns the extracted program, a textual execution feedback (used to build
refinement prompts) and a validity flag (used by the CGPR acceptance rule).

Unit tests are given as ``ground_truth`` (a JSON string or a dict) in one of three formats:
    stdio:  {"inputs": ["1 2\\n", ...], "outputs": ["3\\n", ...]}                  (APPS / Codeforces style)
    call:   {"fn_name": "add", "inputs": [[1, 2], ...], "outputs": [3, ...]}      (APPS call-based style)
    assert: {"asserts": ["assert add(1, 2) == 3", ...], "setup": "import math"}  (MBPP / HumanEval style)
For call and assert tests an optional "prelude" runs before the program (e.g. the imports of a HumanEval prompt),
and "setup" runs after it (e.g. a `check` function).

Programs run in child processes with time and memory limits. This is NOT a security sandbox: run training in an
isolated container, or swap :meth:`CodeExecutionReward.run_tests` for a remote sandbox such as SandboxFusion.
"""

import ast
import hashlib
import importlib.util
import json
import logging
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Optional, Union

_CODE_BLOCK_RE = re.compile(r"```[ \t]*(?:python3?|py)?[ \t]*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_OPEN_CODE_BLOCK_RE = re.compile(r"```[ \t]*(?:python3?|py)?[ \t]*\n(.*)$", re.DOTALL | re.IGNORECASE)
_REPORT_MARKER = "__CGPR_REPORT__"

logger = logging.getLogger(__name__)

_STDIO_RUNNER = r"""
import runpy
import sys


def _set_limits(memory_mb):
    try:
        import resource

        if memory_mb > 0:
            limit = memory_mb * 1024 * 1024
            resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    except Exception:
        pass


solution_path, memory_mb = sys.argv[1], int(sys.argv[2])
_set_limits(memory_mb)
sys.argv = [solution_path]
runpy.run_path(solution_path, run_name="__main__")
"""

_FUNCTION_HARNESS = r"""
import io
import json
import signal
import sys
import traceback


class _Timeout(Exception):
    pass


def _on_alarm(signum, frame):
    raise _Timeout()


def _set_limits(memory_mb):
    try:
        import resource

        if memory_mb > 0:
            limit = memory_mb * 1024 * 1024
            resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    except Exception:
        pass


def _normalize(value):
    try:
        return json.loads(json.dumps(value))
    except Exception:
        return value


def _equal(result, expected):
    result, expected = _normalize(result), _normalize(expected)
    if result == expected:
        return True
    # APPS call-based outputs are often wrapped in a list.
    if isinstance(expected, list) and len(expected) == 1 and result == expected[0]:
        return True
    if isinstance(result, (int, float)) and isinstance(expected, (int, float)):
        return abs(result - expected) <= 1e-6 * max(1.0, abs(expected))
    return False


def _short_repr(value, limit=300):
    text = repr(value)
    return text if len(text) <= limit else text[:limit] + "..."


def main():
    spec_path, solution_path, memory_mb, timeout = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4])
    _set_limits(memory_mb)
    with open(spec_path) as f:
        spec = json.load(f)
    with open(solution_path) as f:
        code = f.read()

    real_stdout = sys.stdout
    sys.stdout = io.StringIO()
    sys.stdin = io.StringIO("")
    signal.signal(signal.SIGALRM, _on_alarm)

    report = {"loaded": False, "load_error": None, "results": []}
    namespace = {"__name__": "__solution__"}
    try:
        signal.setitimer(signal.ITIMER_REAL, timeout)
        if spec.get("prelude"):
            exec(spec["prelude"], namespace)
        exec(compile(code, "solution.py", "exec"), namespace)
        if spec.get("setup"):
            exec(spec["setup"], namespace)
        report["loaded"] = True
    except _Timeout:
        report["load_error"] = "Time limit exceeded while loading the program."
    except BaseException:
        report["load_error"] = traceback.format_exc(limit=-5)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)

    fn = None
    if report["loaded"] and spec["kind"] == "call":
        fn_name = spec["fn_name"]
        fn = namespace.get(fn_name)
        if fn is None and "Solution" in namespace:
            fn = getattr(namespace["Solution"](), fn_name, None)
        if fn is None:
            report["loaded"] = False
            report["load_error"] = f"NameError: function '{fn_name}' is not defined."

    if report["loaded"]:
        for test in spec["tests"]:
            entry = {"passed": False, "error": None, "timeout": False, "got": None}
            try:
                signal.setitimer(signal.ITIMER_REAL, timeout)
                if spec["kind"] == "call":
                    args = test["input"] if isinstance(test["input"], list) else [test["input"]]
                    result = fn(*args)
                    entry["passed"] = _equal(result, test["output"])
                    entry["got"] = _short_repr(result)
                else:
                    exec(test["assert"], namespace)
                    entry["passed"] = True
            except _Timeout:
                entry["timeout"] = True
            except AssertionError:
                entry["got"] = "AssertionError"
            except BaseException:
                entry["error"] = traceback.format_exc(limit=-5)
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
            report["results"].append(entry)
            if entry["timeout"]:
                break

    real_stdout.write("\n" + "__CGPR_REPORT__" + json.dumps(report) + "\n")
    real_stdout.flush()


main()
"""


def extract_code(text: str) -> str:
    """Return the last fenced code block of a response, or the whole response if it has no fence."""
    blocks = _CODE_BLOCK_RE.findall(text)
    if blocks:
        return blocks[-1].strip("\n")
    match = _OPEN_CODE_BLOCK_RE.search(text)
    if match:
        return match.group(1).strip("\n")
    return text.strip()


def _as_text(value: Any) -> str:
    if isinstance(value, list):
        return "\n".join(str(v) for v in value)
    return str(value)


def outputs_match(expected: Any, actual: str, float_tol: float = 1e-6) -> bool:
    """Whitespace-insensitive comparison of program outputs with a float tolerance."""
    expected = _as_text(expected)
    if expected.strip() == actual.strip():
        return True
    expected_lines = [line.strip() for line in expected.strip().splitlines()]
    actual_lines = [line.strip() for line in actual.strip().splitlines()]
    if expected_lines == actual_lines:
        return True
    expected_tokens, actual_tokens = expected.split(), actual.split()
    if len(expected_tokens) != len(actual_tokens):
        return False
    for e, a in zip(expected_tokens, actual_tokens, strict=True):
        if e == a:
            continue
        try:
            e_val, a_val = float(e), float(a)
        except ValueError:
            return False
        if abs(e_val - a_val) > float_tol * max(1.0, abs(e_val)):
            return False
    return True


@dataclass
class TestSpec:
    kind: str  # "stdio" | "call" | "assert"
    tests: list[dict] = field(default_factory=list)
    fn_name: Optional[str] = None
    setup: str = ""
    prelude: str = ""

    def __len__(self) -> int:
        return len(self.tests)


def parse_tests(ground_truth: Union[str, dict], max_tests: Optional[int] = None) -> TestSpec:
    """Parse a ``ground_truth`` field into a :class:`TestSpec` (see the module docstring for the formats)."""
    data = json.loads(ground_truth) if isinstance(ground_truth, str) else dict(ground_truth)
    if "asserts" in data or "test_list" in data:
        asserts = list(data.get("asserts", data.get("test_list")))
        spec = TestSpec(kind="assert", tests=[{"assert": a} for a in asserts], setup=data.get("setup", "") or "")
    elif "inputs" in data and "outputs" in data:
        inputs, outputs = list(data["inputs"]), list(data["outputs"])
        if len(inputs) != len(outputs):
            raise ValueError(f"inputs/outputs length mismatch: {len(inputs)} vs {len(outputs)}")
        tests = [{"input": i, "output": o} for i, o in zip(inputs, outputs, strict=True)]
        fn_name = data.get("fn_name")
        spec = TestSpec(kind="call" if fn_name else "stdio", tests=tests, fn_name=fn_name)
    else:
        raise ValueError(f"Unrecognized test specification with keys {sorted(data)}")
    spec.prelude = data.get("prelude", "") or ""
    if max_tests is not None and max_tests > 0:
        spec.tests = spec.tests[:max_tests]
    if not spec.tests:
        raise ValueError("Test specification has no tests")
    return spec


@dataclass
class ExecutionResult:
    num_tests: int
    num_passed: int = 0
    # The program ran every executed test without an unhandled exception or a time-out.
    exec_ok: bool = False
    # Description of the first failure, None if every test passed.
    failure: Optional[str] = None


def _tail(text: str, max_lines: int = 15) -> str:
    lines = text.strip().splitlines()
    return "\n".join(lines[-max_lines:])


def _clip(text: Any, max_chars: int = 500) -> str:
    text = _as_text(text)
    return text if len(text) <= max_chars else text[:max_chars] + "..."


class CodeExecutionReward:
    """Execution-based scalar reward with feedback for refinement.

    Args:
        w_exec / w_test / w_static: Weights of the reward components (paper: 0.1 / 0.8 / 0.1).
        timeout: Time limit per test case in seconds (paper: 10).
        max_tests: Maximum number of test cases executed per program (first ``max_tests``).
        memory_limit_mb: Address space limit of the child process (Linux only, 0 disables).
        use_mypy / use_linter: Enable the static analysis tools; missing tools are skipped.
        static_timeout: Time limit of each static analysis call.
        feedback_reveals_expected: Put expected outputs of failing tests into the feedback.
        max_feedback_chars: Length limit of the feedback string.
        python_executable: Interpreter used to run the programs.
        static_cache_size: Number of static analysis results cached by program hash.
    """

    def __init__(
        self,
        w_exec: float = 0.1,
        w_test: float = 0.8,
        w_static: float = 0.1,
        timeout: float = 10.0,
        max_tests: int = 20,
        memory_limit_mb: int = 2048,
        use_mypy: bool = True,
        use_linter: bool = True,
        static_timeout: float = 30.0,
        feedback_reveals_expected: bool = True,
        max_feedback_chars: int = 2000,
        python_executable: Optional[str] = None,
        static_cache_size: int = 4096,
    ):
        for name, weight in (("w_exec", w_exec), ("w_test", w_test), ("w_static", w_static)):
            if weight < 0:
                raise ValueError(f"{name} must be non-negative, got {weight}")
        self.w_exec, self.w_test, self.w_static = w_exec, w_test, w_static
        self.timeout = timeout
        self.max_tests = max_tests
        self.memory_limit_mb = memory_limit_mb if sys.platform.startswith("linux") else 0
        self.use_mypy = use_mypy and importlib.util.find_spec("mypy") is not None
        self.ruff_path = shutil.which("ruff") if use_linter else None
        self.use_pyflakes = use_linter and self.ruff_path is None and importlib.util.find_spec("pyflakes") is not None
        self.static_timeout = static_timeout
        self.feedback_reveals_expected = feedback_reveals_expected
        self.max_feedback_chars = max_feedback_chars
        self.python_executable = python_executable or sys.executable
        self._static_cache: OrderedDict[str, tuple[float, list[str]]] = OrderedDict()
        self._static_cache_size = static_cache_size
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ public API

    def __call__(self, solution_str: str, ground_truth: Union[str, dict]) -> dict[str, Any]:
        """Score a model response.

        Returns:
            A dict with ``score`` and the extra info consumed by CGPR: ``code``, ``feedback``, ``valid``. The set of
            keys is the same for every input, as required by verl's reward extra info.
        """
        code = extract_code(solution_str)
        result: dict[str, Any] = {
            "score": 0.0,
            "acc": 0.0,
            "r_exec": 0.0,
            "r_test": 0.0,
            "r_static": 0.0,
            "num_tests": 0,
            "num_passed": 0,
            "valid": False,
            "code": code,
            "feedback": "",
        }
        if not code.strip():
            result["feedback"] = "No Python code was found in the response."
            return result
        try:
            ast.parse(code)
        except SyntaxError as e:
            result["feedback"] = f"SyntaxError: {e.msg} (line {e.lineno})."
            return result

        try:
            spec = parse_tests(ground_truth, self.max_tests)
        except (ValueError, TypeError) as e:
            # A broken dataset row must not kill the reward worker; it simply yields no learning signal.
            logger.warning("Invalid test specification: %s", e)
            result["feedback"] = "The problem has no valid unit tests."
            return result
        execution = self.run_tests(code, spec)
        r_static, static_messages = self.static_analysis(code)

        r_exec = 1.0 if execution.exec_ok else 0.0
        r_test = execution.num_passed / execution.num_tests
        result.update(
            score=self.w_exec * r_exec + self.w_test * r_test + self.w_static * r_static,
            acc=1.0 if execution.num_passed == execution.num_tests else 0.0,
            r_exec=r_exec,
            r_test=r_test,
            r_static=r_static,
            num_tests=execution.num_tests,
            num_passed=execution.num_passed,
            valid=True,
            feedback=self._build_feedback(execution, static_messages),
        )
        return result

    def run_tests(self, code: str, spec: TestSpec) -> ExecutionResult:
        with tempfile.TemporaryDirectory(prefix="cgpr_exec_") as workdir:
            solution_path = os.path.join(workdir, "solution.py")
            with open(solution_path, "w") as f:
                f.write(code)
            if spec.kind == "stdio":
                return self._run_stdio_tests(solution_path, spec, workdir)
            return self._run_function_tests(solution_path, spec, workdir)

    def static_analysis(self, code: str) -> tuple[float, list[str]]:
        """r_static: mean over the available tools of 1 / (1 + number of reported issues)."""
        try:
            ast.parse(code)
        except SyntaxError as e:
            return 0.0, [f"SyntaxError: {e.msg} (line {e.lineno})"]

        key = hashlib.sha1(code.encode("utf-8")).hexdigest()
        with self._lock:
            if key in self._static_cache:
                self._static_cache.move_to_end(key)
                return self._static_cache[key]

        scores: list[float] = []
        messages: list[str] = []
        with tempfile.TemporaryDirectory(prefix="cgpr_static_") as workdir:
            path = os.path.join(workdir, "solution.py")
            with open(path, "w") as f:
                f.write(code)
            for tool in (self._run_mypy, self._run_linter):
                issues = tool(path, workdir)
                if issues is None:
                    continue
                scores.append(1.0 / (1.0 + len(issues)))
                messages.extend(issues)
        value = (sum(scores) / len(scores) if scores else 1.0, messages)

        with self._lock:
            self._static_cache[key] = value
            if len(self._static_cache) > self._static_cache_size:
                self._static_cache.popitem(last=False)
        return value

    # ------------------------------------------------------------------ execution

    def _env(self, workdir: str) -> dict[str, str]:
        return {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": workdir,
            "PYTHONHASHSEED": "0",
            "PYTHONIOENCODING": "utf-8",
            "PYTHONDONTWRITEBYTECODE": "1",
        }

    def _run_process(
        self, args: list[str], workdir: str, timeout: float, stdin: Optional[str] = None
    ) -> tuple[int, str, str, bool]:
        """Run a child process in its own session; kill the whole group on time-out."""
        proc = subprocess.Popen(
            args,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=workdir,
            env=self._env(workdir),
            start_new_session=True,
            text=True,
            errors="replace",
        )
        try:
            stdout, stderr = proc.communicate(input=stdin, timeout=timeout)
            return proc.returncode, stdout, stderr, False
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            stdout, stderr = proc.communicate()
            return -signal.SIGKILL, stdout, stderr, True

    def _run_stdio_tests(self, solution_path: str, spec: TestSpec, workdir: str) -> ExecutionResult:
        runner_path = os.path.join(workdir, "runner.py")
        with open(runner_path, "w") as f:
            f.write(_STDIO_RUNNER)

        result = ExecutionResult(num_tests=len(spec), exec_ok=True)
        for index, test in enumerate(spec.tests):
            stdin = _as_text(test["input"])
            args = [self.python_executable, "-I", runner_path, solution_path, str(self.memory_limit_mb)]
            returncode, stdout, stderr, timed_out = self._run_process(args, workdir, self.timeout, stdin)
            if timed_out:
                result.exec_ok = False
                result.failure = result.failure or (
                    f"Test {index + 1}: time limit exceeded ({self.timeout:g}s).\nInput:\n{_clip(stdin)}"
                )
                # Programs that hang will hang on the remaining tests too; count them as failed.
                break
            if returncode != 0:
                result.exec_ok = False
                result.failure = result.failure or (
                    f"Test {index + 1}: runtime error.\nInput:\n{_clip(stdin)}\n{_tail(stderr)}"
                )
                continue
            if outputs_match(test["output"], stdout):
                result.num_passed += 1
            elif result.failure is None:
                failure = f"Test {index + 1}: wrong answer.\nInput:\n{_clip(stdin)}\n"
                if self.feedback_reveals_expected:
                    failure += f"Expected output:\n{_clip(test['output'])}\n"
                result.failure = failure + f"Actual output:\n{_clip(stdout)}"
        return result

    def _run_function_tests(self, solution_path: str, spec: TestSpec, workdir: str) -> ExecutionResult:
        harness_path = os.path.join(workdir, "harness.py")
        spec_path = os.path.join(workdir, "spec.json")
        with open(harness_path, "w") as f:
            f.write(_FUNCTION_HARNESS)
        with open(spec_path, "w") as f:
            json.dump(
                {
                    "kind": spec.kind,
                    "fn_name": spec.fn_name,
                    "setup": spec.setup,
                    "prelude": spec.prelude,
                    "tests": spec.tests,
                },
                f,
            )

        args = [
            self.python_executable,
            "-I",
            harness_path,
            spec_path,
            solution_path,
            str(self.memory_limit_mb),
            str(self.timeout),
        ]
        total_timeout = self.timeout * (len(spec) + 1) + 5.0
        _, stdout, stderr, timed_out = self._run_process(args, workdir, total_timeout)

        result = ExecutionResult(num_tests=len(spec))
        report = None
        for line in reversed(stdout.splitlines()):
            if line.startswith(_REPORT_MARKER):
                report = json.loads(line[len(_REPORT_MARKER) :])
                break
        if report is None:
            reason = "time limit exceeded" if timed_out else "the process crashed"
            result.failure = f"Execution failed: {reason}.\n{_tail(stderr)}"
            return result
        if not report["loaded"]:
            result.failure = f"The program failed to load.\n{_tail(report['load_error'] or '')}"
            return result

        result.exec_ok = True
        for index, entry in enumerate(report["results"]):
            if entry["passed"]:
                result.num_passed += 1
                continue
            if entry["timeout"] or entry["error"]:
                result.exec_ok = False
            if result.failure is None:
                result.failure = self._describe_function_failure(spec, index, entry)
        if len(report["results"]) < len(spec):
            # The harness stops after a time-out.
            result.exec_ok = False
        return result

    def _describe_function_failure(self, spec: TestSpec, index: int, entry: dict) -> str:
        test = spec.tests[index]
        if spec.kind == "call":
            call = f"{spec.fn_name}(*{_clip(repr(test['input']), 300)})"
        else:
            call = _clip(test["assert"], 300)
        if entry["timeout"]:
            return f"Test {index + 1}: time limit exceeded ({self.timeout:g}s) on {call}."
        if entry["error"]:
            return f"Test {index + 1}: runtime error on {call}.\n{_tail(entry['error'])}"
        if spec.kind == "assert":
            return f"Test {index + 1} failed: {call}"
        failure = f"Test {index + 1}: wrong answer for {call}.\n"
        if self.feedback_reveals_expected:
            failure += f"Expected: {_clip(repr(test['output']), 300)}\n"
        return failure + f"Got: {entry['got']}"

    def _build_feedback(self, execution: ExecutionResult, static_messages: list[str]) -> str:
        parts = [f"Passed {execution.num_passed}/{execution.num_tests} tests."]
        if execution.failure:
            parts.append(execution.failure)
        if static_messages:
            parts.append("Static analysis:\n" + "\n".join(static_messages[:5]))
        feedback = "\n\n".join(parts)
        if len(feedback) > self.max_feedback_chars:
            feedback = feedback[: self.max_feedback_chars] + "..."
        return feedback

    # ------------------------------------------------------------------ static analysis

    def _run_mypy(self, path: str, workdir: str) -> Optional[list[str]]:
        if not self.use_mypy:
            return None
        # One cache directory per process/thread: mypy caches are not safe for concurrent writers.
        cache_dir = os.path.join(tempfile.gettempdir(), "cgpr_mypy_cache", f"{os.getpid()}_{threading.get_ident()}")
        args = [
            self.python_executable,
            "-m",
            "mypy",
            "--ignore-missing-imports",
            "--follow-imports=silent",
            "--no-error-summary",
            "--no-color-output",
            "--cache-dir",
            cache_dir,
            path,
        ]
        _, stdout, _, timed_out = self._run_static_process(args, workdir)
        if timed_out:
            return None
        return [line.replace(path, "solution.py") for line in stdout.splitlines() if ": error:" in line]

    def _run_linter(self, path: str, workdir: str) -> Optional[list[str]]:
        if self.ruff_path:
            args = [self.ruff_path, "check", "--no-cache", "--quiet", "--output-format=concise", path]
        elif self.use_pyflakes:
            args = [self.python_executable, "-m", "pyflakes", path]
        else:
            return None
        _, stdout, _, timed_out = self._run_static_process(args, workdir)
        if timed_out:
            return None
        return [line.replace(path, "solution.py") for line in stdout.splitlines() if line.startswith(path)]

    def _run_static_process(self, args: list[str], workdir: str) -> tuple[int, str, str, bool]:
        try:
            result = subprocess.run(
                args, cwd=workdir, capture_output=True, text=True, timeout=self.static_timeout, errors="replace"
            )
            return result.returncode, result.stdout, result.stderr, False
        except subprocess.TimeoutExpired:
            return -1, "", "", True
