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
"""Feedback-conditioned refinement prompts: y_v' ~ pi_old(. | x, y_v, f_v) (Eq. 4)."""

from typing import Any, Iterable

REFINEMENT_TEMPLATE = (
    "Your program was executed against the unit tests and did not pass all of them.\n\n"
    "Execution feedback:\n{feedback}\n\n"
    "Fix the program. Reply with the complete corrected solution in a single ```python code block."
)

_TRUNCATION_MARKER = "\n...[truncated]...\n"


def truncate_middle(text: str, max_chars: int) -> str:
    """Keep the head and the tail of ``text`` so that the result has at most ``max_chars`` characters."""
    if max_chars <= 0:
        return ""
    if len(text) <= max_chars:
        return text
    if max_chars <= len(_TRUNCATION_MARKER):
        return text[:max_chars]
    keep = max_chars - len(_TRUNCATION_MARKER)
    head = keep // 2
    tail = keep - head
    return text[:head] + _TRUNCATION_MARKER + text[len(text) - tail :]


def build_refinement_messages(
    raw_prompt: Iterable[Any],
    code: str,
    feedback: str,
    max_code_chars: int = 6000,
    max_feedback_chars: int = 2000,
) -> list[dict]:
    """Extend the original chat prompt x with the parent program y_v and its execution feedback f_v.

    Code and feedback are truncated so that the refinement prompt fits into ``rollout.prompt_length``; the
    verl agent loop left-truncates longer prompts, which would cut the problem statement.
    """
    messages = [dict(message) for message in raw_prompt]
    code = truncate_middle(code or "", max_code_chars)
    feedback = truncate_middle(feedback or "No feedback available.", max_feedback_chars)
    messages.append({"role": "assistant", "content": f"```python\n{code}\n```"})
    messages.append({"role": "user", "content": REFINEMENT_TEMPLATE.format(feedback=feedback)})
    return messages
