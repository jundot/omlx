# SPDX-License-Identifier: Apache-2.0
"""LiveCodeBench benchmark.

Tests code generation ability using competitive programming problems.
Generates code, executes it in a sandboxed subprocess, and checks output.
Dataset bundled from livecodebench/code_generation_lite on HuggingFace.

SECURITY NOTE: This benchmark executes model-generated code on the local
machine. Mitigations: subprocess with timeout, memory limits via resource
module, temp file cleanup. Users are warned in the UI before running.
"""

import json
import logging
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path

from .base import BaseBenchmark
from .datasets import deterministic_sample, load_jsonl
from .sandbox import limited_python_command

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent / "data"

# Execution limits
EXEC_TIMEOUT_SECONDS = 30
EXEC_MEMORY_LIMIT_BYTES = 256 * 1024 * 1024  # 256 MB


def _extract_code(response: str) -> str:
    """Extract Python code from model response.

    Looks for ```python...``` blocks first, then ```...``` blocks,
    then falls back to the entire response.
    """
    match = re.search(r"```python\s*\n(.*?)```", response, re.DOTALL)
    if match:
        return match.group(1).strip()

    match = re.search(r"```\s*\n(.*?)```", response, re.DOTALL)
    if match:
        return match.group(1).strip()

    lines = response.strip().split("\n")
    code_lines = []
    in_code = False
    for line in lines:
        if not in_code and (
            line.startswith("def ")
            or line.startswith("class ")
            or line.startswith("import ")
            or line.startswith("from ")
            or line.startswith("#")
        ):
            in_code = True
        if in_code:
            code_lines.append(line)

    return "\n".join(code_lines) if code_lines else response.strip()


# Starter signatures use typing names such as `List`.
_FUNCTIONAL_PREAMBLE = "from typing import *\nimport json\nimport math\n"

# Reference outputs are rounded prints (e.g. "1.16667"), so exact float
# equality rejects mathematically correct solutions. Wrong answers diverge
# by orders of magnitude, so a 1e-4 relative / 1e-6 absolute floor only
# absorbs print rounding.
_JSON_CLOSE = '''def _json_close(a, b):
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    if isinstance(a, int) and isinstance(b, int):
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(a, b, rel_tol=1e-4, abs_tol=1e-6)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_json_close(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_json_close(a[k], b[k]) for k in a)
    return a == b
'''


def _entry_point(starter_code: str) -> str:
    """Method a functional problem asks the model to implement."""
    return re.search(r"def\s+(\w+)\s*\(", starter_code).group(1)


def _functional_script(code: str, item: dict) -> str:
    """Wrap a functional solution in a self-checking script."""
    cases = json.dumps(list(zip(item["inputs"][:3], item["outputs"][:3])))
    return (
        f"{_FUNCTIONAL_PREAMBLE}\n{_JSON_CLOSE}\n{code}\n\n"
        "_solution = Solution()\n"
        f"for _raw, _expected in {cases}:\n"
        "    _args = [json.loads(_line) for _line in _raw.split('\\n')]\n"
        f"    _got = _solution.{_entry_point(item['starter_code'])}(*_args)\n"
        "    if isinstance(_got, tuple):\n"
        "        _got = list(_got)\n"
        "    assert _json_close(_got, json.loads(_expected))\n"
    )


def _execute_code(code: str, stdin_input: str = "") -> tuple[str, bool, str]:
    """Execute Python code in a subprocess with safety limits.

    Returns:
        (stdout, success, error_message)
    """
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".py", delete=False
    ) as f:
        f.write(code)
        tmp_path = f.name

    try:
        result = subprocess.run(
            limited_python_command(
                tmp_path, EXEC_MEMORY_LIMIT_BYTES, EXEC_TIMEOUT_SECONDS + 5
            ),
            input=stdin_input,
            capture_output=True,
            text=True,
            timeout=EXEC_TIMEOUT_SECONDS,
            env={
                "PATH": os.environ.get("PATH", "/usr/bin:/usr/local/bin"),
                "HOME": os.environ.get("HOME", "/tmp"),
                "LANG": "en_US.UTF-8",
            },
        )
        if result.returncode == 0:
            return result.stdout, True, ""
        else:
            return result.stdout, False, result.stderr[:500]
    except subprocess.TimeoutExpired:
        return "", False, "Execution timed out"
    except Exception as e:
        return "", False, str(e)[:500]
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def _check_takahashi_quest(input_text: str, expected: str, actual: str) -> bool:
    """abc333_e accepts any pickup sequence achieving K_min.

    Simulates the printed 0/1 actions over the event list and requires the
    simulated peak inventory to equal the claimed K, which must equal the
    reference K_min.
    """
    actual_lines = actual.strip().split("\n")
    expected_lines = expected.strip().split("\n")
    if not expected_lines:
        return False
    if expected_lines[0].strip() == "-1":
        return len(actual_lines) == 1 and actual_lines[0].strip() == "-1"
    if len(actual_lines) != 2:
        return False
    try:
        k_claim = int(actual_lines[0].strip())
        k_min = int(expected_lines[0].strip())
    except ValueError:
        return False
    if k_claim != k_min:
        return False

    tokens = input_text.split()
    try:
        n = int(tokens[0])
        events = [
            (int(tokens[1 + 2 * i]), int(tokens[2 + 2 * i])) for i in range(n)
        ]
        bits = [int(b) for b in actual_lines[1].split()]
    except (ValueError, IndexError):
        return False
    finds = sum(1 for t, _ in events if t == 1)
    if len(bits) != finds or any(b not in (0, 1) for b in bits):
        return False

    held: dict[int, int] = {}
    peak = 0
    bit_i = 0
    for t, x in events:
        if t == 1:
            if bits[bit_i]:
                held[x] = held.get(x, 0) + 1
            bit_i += 1
        else:
            if held.get(x, 0) <= 0:
                return False
            held[x] -= 1
        peak = max(peak, sum(held.values()))
    return peak == k_claim


# Problems whose public tests accept answers other than the reference
# output. Each checker takes (stdin, expected stdout, actual stdout).
_SPECIAL_CHECKERS = {
    "abc333_e": _check_takahashi_quest,
}

# Self-declared interactive problems have no static stdin to replay; a
# correct interactive solution can never pass, so they are ungradable here.
_INTERACTIVE_MARKER = "This is an interactive problem"


class LiveCodeBenchBenchmark(BaseBenchmark):
    """LiveCodeBench: code generation with sandboxed execution."""

    name = "livecodebench"
    quick_size = 100
    auto_detect_thinking = False
    blocking_scoring = True
    expected_label = "(test cases)"
    predicted_max_chars = 200

    async def load_dataset(self, sample_size: int = 0) -> list[dict]:
        """Load LiveCodeBench from bundled data."""
        items = load_jsonl(DATA_DIR / "livecodebench.jsonl")

        normalized = []
        interactive_excluded = 0
        for i, item in enumerate(items):
            if _INTERACTIVE_MARKER in item.get("question_content", "")[:200]:
                interactive_excluded += 1
                continue
            test_cases_str = item.get("public_test_cases", "[]")
            if isinstance(test_cases_str, str):
                try:
                    test_cases = json.loads(test_cases_str)
                except (json.JSONDecodeError, TypeError):
                    test_cases = []
            else:
                test_cases = test_cases_str

            if not isinstance(test_cases, list) or not test_cases:
                continue

            inputs = [tc.get("input", "") for tc in test_cases]
            outputs = [tc.get("output", "") for tc in test_cases]

            if not inputs or not outputs:
                continue

            normalized.append({
                "id": item.get("question_id", str(i)),
                "title": item.get("question_title", f"Problem {i}"),
                "description": item.get("question_content", ""),
                "inputs": inputs,
                "outputs": outputs,
                "difficulty": item.get("difficulty", ""),
                "starter_code": item.get("starter_code", ""),
                "testtype": test_cases[0].get("testtype", "stdin"),
            })

        if interactive_excluded:
            logger.info(
                "LiveCodeBench: excluded %d interactive problems "
                "(no interactive judge)",
                interactive_excluded,
            )
        logger.info(f"LiveCodeBench: loaded {len(normalized)} problems")

        self.dataset_total = len(normalized)
        if sample_size == 0:
            return normalized

        return deterministic_sample(normalized, sample_size)

    def get_max_tokens(self) -> int:
        return 16384

    def format_prompt(self, item: dict) -> list[dict[str, str]]:
        """Format as a coding problem prompt."""
        description = item["description"]
        if item.get("testtype") == "functional":
            instruction = (
                "Implement the function in the signature below and return its result; "
                "do not read from stdin or print to stdout."
            )
            signature = f"\nSignature:\n{item['starter_code']}\n"
        else:
            instruction = "Read input from stdin and print the output to stdout."
            signature = ""
        prompt = (
            "Solve the following programming problem in Python. "
            f"{instruction} "
            "Provide only the complete Python code, no explanations.\n\n"
            f"Problem:\n{description}\n"
            f"{signature}\n"
            "Solution:"
        )
        return [{"role": "user", "content": prompt}]

    def extract_answer(self, response: str, item: dict) -> str:
        """Extract code from the response (last code block to skip drafts)."""
        return self._extract_last_code_block(response)

    def check_answer(self, predicted: str, item: dict) -> bool:
        """Execute code and check against test cases.

        Runs the first 3 test cases to keep execution time reasonable.
        """
        if not predicted.strip():
            return False

        if item.get("testtype") == "functional":
            _, success, _ = _execute_code(_functional_script(predicted, item))
            return success

        inputs = item["inputs"][:3]
        outputs = item["outputs"][:3]

        for inp, expected_out in zip(inputs, outputs):
            stdin_input = inp if isinstance(inp, str) else str(inp)
            expected = expected_out.strip() if isinstance(expected_out, str) else str(expected_out).strip()

            stdout, success, error = _execute_code(predicted, stdin_input)
            if not success:
                return False

            actual = stdout.strip()
            if actual == expected:
                continue

            checker = _SPECIAL_CHECKERS.get(item["id"])
            if checker is None or not checker(stdin_input, expected, actual):
                return False

        return True
