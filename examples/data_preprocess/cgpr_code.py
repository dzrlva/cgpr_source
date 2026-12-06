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
"""Build CGPR train / validation / evaluation parquet files.

Train: ~12k competitive-programming problems with unit tests (deepmind/code_contests train split, stdio tests),
       matching the "12,000 Python problems curated from competitive programming archives" of the paper.
Val:   code_contests valid split (used for in-training validation).
Eval:  HumanEval+ and MBPP+ (EvalPlus), APPS introductory test split, Codeforces subset of code_contests test.

The ground truth of every row is a JSON test specification understood by
verl.experimental.cgpr.reward.CodeExecutionReward.

Usage:
    python3 examples/data_preprocess/cgpr_code.py --local_save_dir ~/data/cgpr
"""

import argparse
import json
import os
import re

import datasets

STDIO_INSTRUCTION = (
    "Solve the following competitive programming problem in Python 3. "
    "The program must read from standard input and write to standard output.\n\n"
    "{problem}\n\n"
    "Return the complete program in a single ```python code block."
)
CALL_INSTRUCTION = (
    "Solve the following programming problem in Python 3.\n\n"
    "{problem}\n\n"
    "Use the following starter code:\n```python\n{starter}\n```\n\n"
    "Return the complete solution in a single ```python code block."
)
HUMANEVAL_INSTRUCTION = (
    "Complete the following Python function. Return the full implementation, including the signature and the "
    "imports it needs, in a single ```python code block.\n\n```python\n{prompt}```"
)
MBPP_INSTRUCTION = (
    "{prompt}\nYour code should pass this test:\n{example}\n\n"
    "Return the complete solution in a single ```python code block."
)

CODEFORCES_SOURCE = 2  # deepmind/code_contests Source enum


def make_row(data_source, content, ground_truth, split, index, name):
    return {
        "data_source": data_source,
        "prompt": [{"role": "user", "content": content}],
        "ability": "code",
        "reward_model": {"style": "rule", "ground_truth": json.dumps(ground_truth)},
        "extra_info": {"split": split, "index": index, "name": name},
    }


def code_contests_rows(split, max_tests, only_codeforces=False, limit=None):
    dataset = datasets.load_dataset("deepmind/code_contests", split=split)
    rows = []
    for example in dataset:
        if only_codeforces and example["source"] != CODEFORCES_SOURCE:
            continue
        inputs, outputs = [], []
        for key in ("public_tests", "private_tests", "generated_tests"):
            inputs.extend(example[key]["input"])
            outputs.extend(example[key]["output"])
        if not inputs:
            continue
        ground_truth = {"inputs": inputs[:max_tests], "outputs": outputs[:max_tests]}
        content = STDIO_INSTRUCTION.format(problem=example["description"].strip())
        data_source = "codeforces" if only_codeforces else "code_contests"
        rows.append(make_row(data_source, content, ground_truth, split, len(rows), example["name"]))
        if limit is not None and len(rows) >= limit:
            break
    return rows


def apps_rows(split, difficulty, max_tests):
    from huggingface_hub import hf_hub_download

    path = hf_hub_download("codeparrot/apps", f"{split}.jsonl", repo_type="dataset")
    rows = []
    with open(path) as f:
        for line in f:
            example = json.loads(line)
            if difficulty and example["difficulty"] != difficulty:
                continue
            if not example["input_output"]:
                continue
            tests = json.loads(example["input_output"])
            if not tests.get("inputs"):
                continue
            ground_truth = {"inputs": tests["inputs"][:max_tests], "outputs": tests["outputs"][:max_tests]}
            if tests.get("fn_name"):
                ground_truth["fn_name"] = tests["fn_name"]
                content = CALL_INSTRUCTION.format(
                    problem=example["question"].strip(), starter=example["starter_code"].strip()
                )
            else:
                content = STDIO_INSTRUCTION.format(problem=example["question"].strip())
            rows.append(make_row("apps", content, ground_truth, split, len(rows), str(example["problem_id"])))
    return rows


def import_lines(code):
    return "\n".join(line for line in code.splitlines() if re.match(r"^(import|from)\s", line))


def humaneval_plus_rows():
    dataset = datasets.load_dataset("evalplus/humanevalplus", split="test")
    rows = []
    for example in dataset:
        ground_truth = {
            "prelude": import_lines(example["prompt"]),
            "setup": example["test"],
            "asserts": [f"check({example['entry_point']})"],
        }
        content = HUMANEVAL_INSTRUCTION.format(prompt=example["prompt"])
        rows.append(make_row("humanevalplus", content, ground_truth, "test", len(rows), example["task_id"]))
    return rows


def mbpp_plus_rows():
    dataset = datasets.load_dataset("evalplus/mbppplus", split="test")
    rows = []
    for example in dataset:
        ground_truth = {"prelude": "\n".join(example.get("test_imports") or []), "asserts": [example["test"]]}
        content = MBPP_INSTRUCTION.format(prompt=example["prompt"].strip(), example=example["test_list"][0])
        rows.append(make_row("mbppplus", content, ground_truth, "test", len(rows), str(example["task_id"])))
    return rows


def save(rows, path):
    datasets.Dataset.from_list(rows).to_parquet(path)
    print(f"wrote {len(rows)} rows to {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local_save_dir", default="~/data/cgpr")
    parser.add_argument("--max_train", type=int, default=12000)
    parser.add_argument("--max_tests", type=int, default=30, help="test cases stored per problem")
    parser.add_argument("--num_codeforces_eval", type=int, default=150)
    args = parser.parse_args()

    out_dir = os.path.expanduser(args.local_save_dir)
    os.makedirs(out_dir, exist_ok=True)

    save(code_contests_rows("train", args.max_tests, limit=args.max_train), os.path.join(out_dir, "train.parquet"))
    save(code_contests_rows("valid", args.max_tests), os.path.join(out_dir, "val.parquet"))

    save(humaneval_plus_rows(), os.path.join(out_dir, "eval_humanevalplus.parquet"))
    save(mbpp_plus_rows(), os.path.join(out_dir, "eval_mbppplus.parquet"))
    save(apps_rows("test", "introductory", args.max_tests), os.path.join(out_dir, "eval_apps_intro.parquet"))
    save(
        code_contests_rows("test", args.max_tests, only_codeforces=True, limit=args.num_codeforces_eval),
        os.path.join(out_dir, "eval_codeforces.parquet"),
    )
