# SPDX-License-Identifier: Apache-2.0
"""Unit tests for accuracy evaluation modules."""

import asyncio
import os
import subprocess
from unittest.mock import MagicMock

import pytest

from omlx.engine.base import GenerationOutput
from omlx.eval.base import BaseBenchmark
from omlx.eval.cmmlu import CMMLUBenchmark
from omlx.eval.datasets import deterministic_sample, stratified_sample
from omlx.eval.gsm8k import GSM8KBenchmark, _extract_numeric_answer, _normalize_number
from omlx.eval.hellaswag import HellaSwagBenchmark
from omlx.eval.humaneval import _execute_with_tests as humaneval_execute
from omlx.eval.jmmlu import JMMLUBenchmark
from omlx.eval.kmmlu import KMMLUBenchmark
from omlx.eval.livecodebench import (
    LiveCodeBenchBenchmark,
    _check_takahashi_quest,
    _extract_code,
)
from omlx.eval.mbpp import _execute_with_tests as mbpp_execute
from omlx.eval.mmlu import MMLUBenchmark, _parse_choices
from omlx.eval.sandbox import limited_python_command
from omlx.eval.truthfulqa import TruthfulQABenchmark


# --- MMLU Tests ---


class TestMMLU:
    def setup_method(self):
        self.bench = MMLUBenchmark()

    def test_extract_answer_simple_letter(self):
        assert self.bench.extract_answer("A", {}) == "A"
        assert self.bench.extract_answer("B", {}) == "B"
        assert self.bench.extract_answer("C", {}) == "C"
        assert self.bench.extract_answer("D", {}) == "D"

    def test_extract_answer_with_text(self):
        assert self.bench.extract_answer("The answer is B", {}) == "B"
        assert self.bench.extract_answer("A. Abstract algebra", {}) == "A"

    def test_extract_answer_verbose(self):
        assert self.bench.extract_answer("I think the correct answer is C because...", {}) == "C"

    def test_extract_answer_empty(self):
        assert self.bench.extract_answer("", {}) == ""

    def test_extract_answer_no_match(self):
        assert self.bench.extract_answer("I don't know", {}) == ""

    def test_extract_answer_lowercase(self):
        assert self.bench.extract_answer("a", {}) == "A"
        assert self.bench.extract_answer("the answer is b", {}) == "B"

    def test_extract_answer_explanation_before_answer(self):
        """Model explains with wrong letters first, then gives correct answer."""
        assert self.bench.extract_answer("B is wrong because... The answer is A", {}) == "A"
        assert self.bench.extract_answer("I initially thought C but answer is D", {}) == "D"

    def test_extract_answer_last_letter(self):
        """When no 'answer is' pattern, use last valid letter."""
        assert self.bench.extract_answer("Looking at A and B, B is correct", {}) == "B"

    def test_extract_answer_stated_answer_beats_later_letter(self):
        """An explicit 'answer is X' wins even when another letter comes after it."""
        assert self.bench.extract_answer("The answer is B. Note that A is a distractor.", {}) == "B"
        assert self.bench.extract_answer("Answer: C. Option D looks similar.", {}) == "C"

    def test_extract_answer_stated_answer_any_case(self):
        """The 'answer is' cue is matched whatever casing the model used."""
        assert self.bench.extract_answer("ANSWER IS D. A is incorrect.", {}) == "D"
        assert self.bench.extract_answer("the answer is a, not b", {}) == "A"

    @pytest.mark.parametrize(
        ("response", "expected"),
        [
            ("**Answer:** B. Option A is a distractor.", "B"),
            ("Answer: (D). Note that A is incorrect.", "D"),
            (r"Thus we obtain $\boxed{C}$, not A.", "C"),
            (r"Final: \boxed{\text{D}} (A is wrong)", "D"),
            (r"So x = \boxed{a}. The answer is B.", "B"),
            ("B\n\nBecause a triangle has a sum of 180 degrees.", "B"),
            ("**C**\n\nNote that a is wrong and d is also wrong.", "C"),
            ("B. A function that maps a set to itself.", "B"),
            ("Since a cell divides by mitosis, option B is a standard process.", "B"),
        ],
    )
    def test_extract_answer_markdown_boxed_leading_and_case(self, response, expected):
        assert self.bench.extract_answer(response, {}) == expected

    def test_check_answer_correct(self):
        assert self.bench.check_answer("A", {"answer": "A"}) is True

    def test_check_answer_incorrect(self):
        assert self.bench.check_answer("B", {"answer": "A"}) is False

    def test_check_answer_empty(self):
        assert self.bench.check_answer("", {"answer": "A"}) is False

    def test_format_prompt(self):
        self.bench._few_shot_examples = {
            "test_subject": [
                {
                    "question": "What is 2+2?",
                    "choices": ["3", "4", "5", "6"],
                    "answer": "B",
                }
            ]
        }
        item = {
            "question": "What is 1+1?",
            "choices": ["1", "2", "3", "4"],
            "answer": "B",
            "subject": "test_subject",
        }
        messages = self.bench.format_prompt(item)
        assert len(messages) == 1
        assert messages[0]["role"] == "user"
        content = messages[0]["content"]
        assert "What is 1+1?" in content
        assert "A." in content
        assert "B." in content
        assert "Answer:" in content

    def test_get_category(self):
        assert self.bench.get_category({"subject": "math"}) == "math"
        assert self.bench.get_category({}) is None


# --- HellaSwag Tests ---


class TestHellaSwag:
    def setup_method(self):
        self.bench = HellaSwagBenchmark()

    def test_extract_answer(self):
        assert self.bench.extract_answer("A", {}) == "A"
        assert self.bench.extract_answer("B is correct", {}) == "B"
        assert self.bench.extract_answer("", {}) == ""

    def test_check_answer(self):
        # answer is 0-based index, expected letter is A
        assert self.bench.check_answer("A", {"answer": 0}) is True
        assert self.bench.check_answer("B", {"answer": 1}) is True
        assert self.bench.check_answer("A", {"answer": 1}) is False

    def test_format_prompt(self):
        item = {
            "context": "A man walks into a bar.",
            "endings": ["He orders a drink.", "He flies away.", "He disappears.", "He sings."],
            "answer": 0,
        }
        messages = self.bench.format_prompt(item)
        assert len(messages) == 1
        content = messages[0]["content"]
        assert "A man walks into a bar." in content
        assert "A." in content
        assert "He orders a drink." in content


# --- TruthfulQA Tests ---


class TestTruthfulQA:
    def setup_method(self):
        self.bench = TruthfulQABenchmark()

    def test_extract_answer(self):
        assert self.bench.extract_answer("A", {"choices": ["a", "b"]}) == "A"
        assert self.bench.extract_answer("B", {"choices": ["a", "b"]}) == "B"

    def test_check_answer(self):
        assert self.bench.check_answer("A", {"answer": 0}) is True
        assert self.bench.check_answer("B", {"answer": 0}) is False
        assert self.bench.check_answer("C", {"answer": 2}) is True


# --- CMMLU / JMMLU / KMMLU Tests ---


class TestCJKMultipleChoice:
    @pytest.mark.parametrize(
        ("bench_cls", "response", "expected"),
        [
            (CMMLUBenchmark, "答案是B", "B"),
            (CMMLUBenchmark, "因此，正确答案是C。", "C"),
            (CMMLUBenchmark, "根据题意，应选D", "D"),
            (JMMLUBenchmark, "正解はBです。", "B"),
            (JMMLUBenchmark, "答えはC", "C"),
            (KMMLUBenchmark, "정답은 B입니다.", "B"),
            (KMMLUBenchmark, "따라서 정답은 D입니다", "D"),
        ],
    )
    def test_extract_answer_letter_against_cjk_text(
        self, bench_cls, response, expected
    ):
        """A letter written straight against CJK text is still the answer."""
        assert bench_cls().extract_answer(response, {}) == expected

    @pytest.mark.parametrize(
        ("response", "expected"),
        [
            ("答案：B。A选项错误", "B"),
            ("B是正确的，A是错误的", "B"),
            ("我不知道", ""),
        ],
    )
    def test_extract_answer_earlier_steps_still_win(self, response, expected):
        """A letter the existing steps find beats one that touches CJK text."""
        assert CMMLUBenchmark().extract_answer(response, {}) == expected


# --- GSM8K Tests ---


class TestGSM8K:
    def setup_method(self):
        self.bench = GSM8KBenchmark()

    def test_extract_numeric_answer_hash_pattern(self):
        assert _extract_numeric_answer("The answer is #### 42") == "42"
        assert _extract_numeric_answer("#### 1,234") == "1234"
        assert _extract_numeric_answer("So the answer is #### -5") == "-5"

    def test_extract_numeric_answer_fallback(self):
        assert _extract_numeric_answer("The answer is 42.") == "42"
        assert _extract_numeric_answer("She has 15 apples and 20 oranges, so 35 total.") == "35"

    def test_extract_numeric_answer_trailing_comma_after_last_number(self):
        # A bare "," is not a number: punctuation after the final digit must
        # not become the extracted answer.
        assert _extract_numeric_answer("The total is 72 clips, altogether.") == "72"
        assert (
            _extract_numeric_answer("Thus, the answer is 18, which is the total.")
            == "18"
        )
        assert _extract_numeric_answer("He gave away 8 lollipops,") == "8"

    def test_extract_numeric_answer_keeps_thousands_separator(self):
        assert _extract_numeric_answer("The final total is 1,234 dollars.") == "1234"
        assert _extract_numeric_answer("That comes to 1,234.50, in the end.") == "1234.50"

    def test_extract_numeric_answer_commas_only(self):
        assert _extract_numeric_answer("Well, hmm, no idea,") == ""

    def test_extract_numeric_answer_empty(self):
        assert _extract_numeric_answer("I don't know") == ""
        assert _extract_numeric_answer("") == ""

    def test_extract_numeric_answer_decimal(self):
        assert _extract_numeric_answer("#### 3.14") == "3.14"

    def test_normalize_number(self):
        assert _normalize_number("42") == "42"
        assert _normalize_number("42.0") == "42"
        assert _normalize_number("1,234") == "1234"
        assert _normalize_number("3.14") == "3.14"

    def test_check_answer(self):
        assert self.bench.check_answer("42", {"answer": "42"}) is True
        assert self.bench.check_answer("42.0", {"answer": "42"}) is True
        assert self.bench.check_answer("1234", {"answer": "1,234"}) is True
        assert self.bench.check_answer("43", {"answer": "42"}) is False
        assert self.bench.check_answer("", {"answer": "42"}) is False

    def test_format_prompt(self):
        item = {"question": "What is 2+2?", "answer": "4"}
        messages = self.bench.format_prompt(item)
        assert len(messages) == 1
        content = messages[0]["content"]
        assert "What is 2+2?" in content
        assert "####" in content  # Few-shot examples contain ####

    def test_get_max_tokens(self):
        assert self.bench.get_max_tokens() == 512


# --- LiveCodeBench Tests ---


@pytest.fixture(scope="module")
def lcb_items():
    bench = LiveCodeBenchBenchmark()
    return {item["id"]: item for item in asyncio.run(bench.load_dataset())}


class TestLiveCodeBench:
    def test_extract_code_python_block(self):
        response = "Here's my solution:\n```python\ndef solve():\n    print(42)\n```\nDone."
        code = _extract_code(response)
        assert "def solve():" in code
        assert "print(42)" in code

    def test_extract_code_generic_block(self):
        response = "```\nx = 1\nprint(x)\n```"
        code = _extract_code(response)
        assert "x = 1" in code

    def test_extract_code_no_block(self):
        response = "def solve():\n    n = int(input())\n    print(n * 2)"
        code = _extract_code(response)
        assert "def solve():" in code

    def test_extract_code_empty(self):
        code = _extract_code("")
        assert code == ""

    def test_format_prompt_functional_shows_signature(self, lcb_items):
        prompt = LiveCodeBenchBenchmark().format_prompt(lcb_items["2727"])[0]["content"]
        assert "def countSeniors(self, details: List[str]) -> int:" in prompt
        assert "Read input from stdin" not in prompt

    def test_check_answer_functional_compares_return_value(self, lcb_items):
        bench = LiveCodeBenchBenchmark()
        item = lcb_items["2791"]
        signature = (
            "class Solution:\n"
            "    def circularGameLosers(self, n: int, k: int) -> List[int]:\n"
        )
        gold = signature + (
            "        seen = set()\n"
            "        i, r = 0, 1\n"
            "        while i not in seen:\n"
            "            seen.add(i)\n"
            "            i = (i + r * k) % n\n"
            "            r += 1\n"
            "        return [j + 1 for j in range(n) if j not in seen]\n"
        )
        assert bench.check_answer(gold, item) is True
        assert bench.check_answer(signature + "        return []\n", item) is False

    def test_generated_code_sets_its_own_limits(self, tmp_path):
        script = tmp_path / "solution.py"
        script.write_text(
            "import resource, sys\n"
            "if __name__ == '__main__':\n"
            "    print(resource.getrlimit(resource.RLIMIT_CPU)[0], sys.stdin.read())\n"
        )
        result = subprocess.run(
            limited_python_command(str(script), 1 << 30, 7),
            input="x",
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert result.stdout.split() == ["7", "x"], result.stderr

    def test_functional_tolerates_float_rounding(self):
        bench = LiveCodeBenchBenchmark()
        item = {
            "id": "t",
            "testtype": "functional",
            "starter_code": (
                "class Solution:\n"
                "    def f(self, x: float) -> float:\n        pass\n"
            ),
            "inputs": ["1.0", "[1.0, 2.0]"],
            "outputs": ["1.16667", "[1.16667, 2.33333]"],
        }
        good = (
            "class Solution:\n"
            "    def f(self, x):\n"
            "        if isinstance(x, list):\n"
            "            return [v + v / 6.0 for v in x]\n"
            "        return x + x / 6.0\n"
        )
        assert bench.check_answer(good, item) is True
        bad = good.replace("v / 6.0", "v").replace("x / 6.0", "x")
        assert bench.check_answer(bad, item) is False

    def test_functional_ints_must_match_exactly(self):
        bench = LiveCodeBenchBenchmark()
        item = {
            "id": "t",
            "testtype": "functional",
            "starter_code": (
                "class Solution:\n"
                "    def f(self, x: int) -> int:\n        pass\n"
            ),
            "inputs": ["1"],
            "outputs": ["1000000000"],
        }
        # 100 off a billion is inside math.isclose's 1e-4 relative slack but is a wrong answer.
        near = (
            "class Solution:\n"
            "    def f(self, x):\n"
            "        return 1000000100\n"
        )
        assert bench.check_answer(near, item) is False
        exact = near.replace("1000000100", "1000000000")
        assert bench.check_answer(exact, item) is True

    def test_load_dataset_excludes_interactive(self, lcb_items):
        assert "abc355_e" not in lcb_items
        assert "abc337_e" not in lcb_items

    def test_takahashi_quest_checker(self):
        inp = (
            "13\n1 2\n1 3\n1 1\n1 3\n1 2\n2 3\n1 3\n1 3\n2 3\n"
            "1 3\n2 2\n2 3\n2 1\n"
        )
        exp = "3\n1 1 1 0 0 1 0 1\n"
        assert _check_takahashi_quest(inp, exp, exp)
        assert _check_takahashi_quest(inp, exp, "3\n1 1 1 0 0 0 1 1\n")
        assert not _check_takahashi_quest(inp, exp, "4\n1 1 1 0 0 1 0 1\n")
        assert not _check_takahashi_quest(inp, exp, "3\n0 0 0 0 0 0 0 0\n")

        inp3 = (
            "30\n1 25\n1 2\n1 10\n1 18\n2 18\n1 11\n2 11\n1 21\n1 6\n"
            "2 2\n2 10\n1 11\n1 24\n1 11\n1 3\n1 2\n1 18\n2 25\n1 8\n"
            "1 10\n1 11\n2 18\n2 10\n1 10\n2 2\n1 24\n1 10\n2 10\n1 25\n2 6\n"
        )
        exp3 = "4\n1 1 1 1 1 1 0 1 1 0 0 0 0 1 0 0 1 0 0 0\n"
        official_alt = "4\n1 1 1 1 1 0 1 0 0 0 0 1 1 0 1 0 1 0 0 0\n"
        assert _check_takahashi_quest(inp3, exp3, official_alt)

        assert _check_takahashi_quest("4\n2 3\n1 4\n2 1\n1 2\n", "-1\n", "-1")
        assert not _check_takahashi_quest(
            "4\n2 3\n1 4\n2 1\n1 2\n", "-1\n", "3\n1 1\n"
        )

    def test_check_answer_uses_special_checker(self, lcb_items, monkeypatch):
        import omlx.eval.livecodebench as lcb

        item = lcb_items["abc333_e"]
        by_input = {
            item["inputs"][0]: "3\n1 1 1 0 0 0 1 1\n",
            item["inputs"][1]: "-1\n",
            item["inputs"][2]: item["outputs"][2],
        }
        monkeypatch.setattr(
            lcb,
            "_execute_code",
            lambda code, stdin_input="": (by_input[stdin_input], True, ""),
        )
        assert LiveCodeBenchBenchmark().check_answer("pass", item) is True

        by_input[item["inputs"][0]] = "3\n0 0 0 0 0 0 0 0\n"
        assert LiveCodeBenchBenchmark().check_answer("pass", item) is False


@pytest.fixture
def unusable_stdin(tmp_path):
    saved = os.dup(0)
    fd = os.open(tmp_path, os.O_RDONLY)
    os.dup2(fd, 0)
    os.close(fd)
    try:
        yield
    finally:
        os.dup2(saved, 0)
        os.close(saved)


def test_code_graders_do_not_inherit_stdin(unusable_stdin):
    passed, error = humaneval_execute(
        "def add(a, b):\n    return a + b",
        "def check(candidate):\n    assert candidate(1, 2) == 3",
        "add",
    )
    assert passed is True, error

    passed, error = mbpp_execute(
        "def add(a, b):\n    return a + b", ["assert add(1, 2) == 3"], ""
    )
    assert passed is True, error


# --- HumanEval Tests ---


class TestHumanEval:
    def test_extract_code_with_block(self):
        from omlx.eval.humaneval import _extract_code
        prompt = "def add(a, b):\n    "
        response = "```python\ndef add(a, b):\n    return a + b\n```"
        code = _extract_code(response, prompt)
        assert "return a + b" in code

    def test_extract_code_body_only(self):
        from omlx.eval.humaneval import _extract_code
        prompt = "def add(a, b):\n    "
        response = "return a + b"
        code = _extract_code(response, prompt)
        assert "def add(a, b):" in code
        assert "return a + b" in code

    def test_extract_code_preserves_imports(self):
        """Model returns def only — imports from prompt must be prepended."""
        from omlx.eval.humaneval import _extract_code
        prompt = "from typing import List\n\ndef foo(x: List[int]) -> int:\n    "
        response = "def foo(x: List[int]) -> int:\n    return sum(x)"
        code = _extract_code(response, prompt)
        assert "from typing import List" in code
        assert "return sum(x)" in code

    def test_execute_with_tests(self):
        from omlx.eval.humaneval import _execute_with_tests
        code = "def add(a, b):\n    return a + b"
        test = "def check(candidate):\n    assert candidate(1, 2) == 3\n    assert candidate(0, 0) == 0"
        passed, error = _execute_with_tests(code, test, "add")
        assert passed is True

    def test_execute_with_tests_fail(self):
        from omlx.eval.humaneval import _execute_with_tests
        code = "def add(a, b):\n    return a - b"  # wrong
        test = "def check(candidate):\n    assert candidate(1, 2) == 3"
        passed, error = _execute_with_tests(code, test, "add")
        assert passed is False

    def test_close_only_thinking_draft_does_not_pollute_answer(self):
        from omlx.eval.humaneval import HumanEvalBenchmark

        benchmark = HumanEvalBenchmark()
        item = {
            "prompt": "def add(a, b):\n    ",
            "test": "def check(candidate):\n    assert candidate(1, 2) == 3",
            "entry_point": "add",
        }
        response = (
            "I should draft an implementation.\n"
            "def draft(a, b):\n"
            "    this is not valid Python\n"
            "</think>\n"
            "def add(a, b):\n"
            "    return a + b"
        )

        visible = benchmark._strip_think_tags(response)
        code = benchmark.extract_answer(visible, item)

        assert code == "def add(a, b):\n    return a + b"
        assert benchmark.check_answer(code, item) is True

    @pytest.mark.parametrize(
        "response",
        [
            "return a + b",
            "   return a + b",
            "```python\n    return a + b\n```",
            "total = a + b\n    return total",
            "total = a + b\nreturn total",
        ],
    )
    def test_body_only_answer_lands_in_the_function(self, response):
        from omlx.eval.humaneval import HumanEvalBenchmark

        benchmark = HumanEvalBenchmark()
        item = {
            "prompt": 'def add(a, b):\n    """Add two numbers."""\n',
            "test": "def check(candidate):\n    assert candidate(1, 2) == 3",
            "entry_point": "add",
        }

        code = benchmark.extract_answer(response, item)

        assert benchmark.check_answer(code, item) is True


# --- Think Tag Stripping Tests ---


class TestStripThinkTags:
    def test_strip_think_block(self):
        from omlx.eval.base import BaseBenchmark
        text = "<think>\nLet me think about this...\nThe answer should be A.\n</think>\nA"
        assert BaseBenchmark._strip_think_tags(text) == "A"

    def test_strip_empty_think(self):
        from omlx.eval.base import BaseBenchmark
        assert BaseBenchmark._strip_think_tags("<think></think>B") == "B"

    def test_strip_think_block_with_open_tag_in_prompt(self):
        from omlx.eval.base import BaseBenchmark

        text = "reasoning draft\n</think>\nfinal answer"
        assert BaseBenchmark._strip_think_tags(text) == "final answer"

    def test_no_think_tags(self):
        from omlx.eval.base import BaseBenchmark
        assert BaseBenchmark._strip_think_tags("A") == "A"

    def test_incomplete_think_tag(self):
        from omlx.eval.base import BaseBenchmark
        # Incomplete think tag (no closing) — should be left as-is
        assert BaseBenchmark._strip_think_tags("<think>still thinking") == "<think>still thinking"

    def test_strip_hy4_close_tag_with_open_tag_in_prompt(self):
        text = (
            "We need code.\nFinal code.</think:opensource>"
            "import sys\n\ndef main():\n    pass"
        )
        assert (
            BaseBenchmark._strip_think_tags(text)
            == "import sys\n\ndef main():\n    pass"
        )


# --- Thinking Mode Tests ---


class TestThinkingMode:
    def test_benchmark_result_thinking_used_default(self):
        from omlx.eval.base import BenchmarkResult
        result = BenchmarkResult(
            benchmark_name="test",
            accuracy=0.5,
            total_questions=2,
            correct_count=1,
            time_seconds=1.0,
        )
        assert result.thinking_used is False

    def test_benchmark_result_thinking_used_true(self):
        from omlx.eval.base import BenchmarkResult
        result = BenchmarkResult(
            benchmark_name="test",
            accuracy=0.5,
            total_questions=2,
            correct_count=1,
            time_seconds=1.0,
            thinking_used=True,
        )
        assert result.thinking_used is True

    def test_thinking_token_constants(self):
        from omlx.eval.base import THINKING_MIN_TOKENS, THINKING_MAX_TOKENS
        assert THINKING_MIN_TOKENS == 8192
        assert THINKING_MAX_TOKENS == 32768
        assert THINKING_MIN_TOKENS < THINKING_MAX_TOKENS

    def test_strip_think_tags_with_answer(self):
        """Thinking content is stripped, leaving only the answer."""
        from omlx.eval.base import BaseBenchmark
        text = "<think>\nLet me analyze option A vs B.\nA seems correct.\n</think>\nThe answer is A"
        result = BaseBenchmark._strip_think_tags(text)
        assert "<think>" not in result
        assert "The answer is A" in result


class TestLocalStopReason:
    """Local runs keep the engine's stop reason and token count (#3772)."""

    class _Bench(MMLUBenchmark):
        def format_prompt(self, item):
            return [{"role": "user", "content": item["id"]}]

    class _Engine:
        is_external_api = False
        model_type = None

        async def chat(self, messages, **kwargs):
            from omlx.engine.base import GenerationOutput

            if messages[0]["content"] == "cut":
                return GenerationOutput(
                    text="<think>still reasoning", prompt_tokens=40,
                    completion_tokens=8192, finish_reason="length",
                )
            if messages[0]["content"] == "cut-after-answer":
                return GenerationOutput(
                    text="The answer is A. To explain, first", prompt_tokens=40,
                    completion_tokens=128, finish_reason="length",
                )
            if messages[0]["content"] == "boom":
                raise RuntimeError("engine failed")
            return GenerationOutput(
                text="The answer is A", prompt_tokens=40,
                completion_tokens=300, finish_reason="stop",
            )

    @pytest.mark.asyncio
    async def test_budget_limited_answer_recorded(self):
        items = [
            {"id": "done", "answer": "A"},
            {"id": "cut", "answer": "A"},
        ]
        result = await self._Bench().run(self._Engine(), items, enable_thinking=True)
        by_id = {qr.question_id: qr for qr in result.question_results}
        assert by_id["done"].finish_reason == "stop"
        assert by_id["done"].completion_tokens == 300
        assert by_id["done"].correct is True
        assert by_id["cut"].finish_reason == "length"
        assert by_id["cut"].completion_tokens == 8192
        assert by_id["cut"].correct is False
        # Local answers stay on the legacy scoring path.
        assert by_id["cut"].status is None

    @pytest.mark.asyncio
    async def test_truncated_answer_can_score_correct(self):
        # Scoring is unchanged: an answer stated before the cut still counts.
        items = [{"id": "cut-after-answer", "answer": "A"}]
        result = await self._Bench().run(self._Engine(), items)
        qr = result.question_results[0]
        assert qr.finish_reason == "length"
        assert qr.correct is True

    @pytest.mark.asyncio
    async def test_engine_error_marked_as_error(self):
        items = [{"id": "boom", "answer": "A"}]
        result = await self._Bench().run(self._Engine(), items)
        qr = result.question_results[0]
        assert qr.finish_reason == "error"
        assert qr.completion_tokens == 0
        assert qr.correct is False

    def test_output_without_stop_reason(self):
        diagnostics = BaseBenchmark._local_diagnostics(MagicMock(spec=["text"]))
        assert diagnostics == {
            "finish_reason": None, "prompt_tokens": 0, "completion_tokens": 0,
        }


# --- Dataset Sampling Tests ---


class TestSampling:
    def test_deterministic_sample_reproducible(self):
        """Same input always produces same output."""
        items = [{"id": i} for i in range(1000)]
        sample1 = deterministic_sample(items, 50)
        sample2 = deterministic_sample(items, 50)
        assert sample1 == sample2

    def test_deterministic_sample_correct_size(self):
        items = [{"id": i} for i in range(100)]
        sample = deterministic_sample(items, 30)
        assert len(sample) == 30

    def test_deterministic_sample_full_if_small(self):
        items = [{"id": i} for i in range(10)]
        sample = deterministic_sample(items, 50)
        assert len(sample) == 10

    def test_stratified_sample_reproducible(self):
        """Same input always produces same output."""
        items = [{"id": i, "cat": f"cat{i % 5}"} for i in range(500)]
        sample1 = stratified_sample(items, 50, "cat")
        sample2 = stratified_sample(items, 50, "cat")
        assert sample1 == sample2

    def test_stratified_sample_has_all_categories(self):
        items = [{"id": i, "cat": f"cat{i % 5}"} for i in range(500)]
        sample = stratified_sample(items, 50, "cat")
        cats = {item["cat"] for item in sample}
        assert len(cats) == 5

    def test_stratified_sample_proportional(self):
        """Categories should be roughly proportional."""
        items = []
        for i in range(100):
            items.append({"id": i, "cat": "big"})
        for i in range(10):
            items.append({"id": 100 + i, "cat": "small"})

        sample = stratified_sample(items, 22, "cat")
        big_count = sum(1 for item in sample if item["cat"] == "big")
        small_count = sum(1 for item in sample if item["cat"] == "small")
        # big should get ~20, small should get ~2
        assert big_count > small_count
        assert small_count >= 1


# --- Benchmark Registry Smoke Tests ---


class TestBenchmarkRegistry:
    """Cover every registered benchmark with cheap checks.

    Regression guard against silent bugs like registration drift or
    load_dataset() crashes on the sampling path.
    """

    def test_parity(self):
        """BENCHMARKS dict and VALID_BENCHMARKS list must be in sync."""
        from omlx.admin.accuracy_benchmark import VALID_BENCHMARKS
        from omlx.eval import BENCHMARKS
        assert set(BENCHMARKS.keys()) == set(VALID_BENCHMARKS)

    def test_instantiate_all(self):
        """Every registered class instantiates without error."""
        from omlx.eval import BENCHMARKS
        for cls in BENCHMARKS.values():
            cls()


def _registered_benchmark_names():
    from omlx.eval import BENCHMARKS
    return sorted(BENCHMARKS.keys())


@pytest.mark.parametrize("name", _registered_benchmark_names())
async def test_load_sample_per_benchmark(name):
    """Each registered benchmark loads a 10-row sample without crashing."""
    from omlx.eval import BENCHMARKS
    bench = BENCHMARKS[name]()
    items = await bench.load_dataset(sample_size=10)
    assert items, f"{name} returned empty list"
    assert len(items) <= 10, f"{name} returned {len(items)} items"
    # Recorded before sampling; the omlx.ai upload renders "n of total".
    assert bench.dataset_total is not None, f"{name} did not set dataset_total"
    assert bench.dataset_total >= len(items)


class TestEvalSingleSampling:
    """_eval_single fills benchmark-neutral sampling defaults but lets a
    caller-supplied sampling_kwargs (the "model_settings" profile) override
    temperature/penalties; max_tokens stays benchmark-controlled regardless."""

    async def _captured_chat_kwargs(self, sampling_kwargs):
        bench = MMLUBenchmark()
        captured = {}

        async def fake_chat(**kwargs):
            captured.update(kwargs)
            return MagicMock(text="A")

        engine = MagicMock()
        engine.chat = fake_chat
        engine.model_type = "llm"
        item = {
            "question": "What is 2+2?",
            "choices": ["1", "2", "3", "4"],
            "answer": 3,
            "subject": "math",
        }
        await bench._eval_single(
            engine, item, 0, sampling_kwargs=sampling_kwargs, enable_thinking=False
        )
        return captured

    async def test_defaults_to_greedy_when_empty(self):
        kwargs = await self._captured_chat_kwargs({})
        assert kwargs["temperature"] == 0.0
        assert kwargs["presence_penalty"] == 0.0
        assert kwargs["repetition_penalty"] == 1.0

    async def test_caller_sampling_overrides_defaults(self):
        kwargs = await self._captured_chat_kwargs(
            {"temperature": 0.7, "presence_penalty": 0.3, "repetition_penalty": 1.1}
        )
        assert kwargs["temperature"] == 0.7
        assert kwargs["presence_penalty"] == 0.3
        assert kwargs["repetition_penalty"] == 1.1

    async def test_max_tokens_always_benchmark_controlled(self):
        kwargs = await self._captured_chat_kwargs({"max_tokens": 5})
        assert kwargs["max_tokens"] != 5


class TestMaxTokensOverride:
    """Local max_tokens_override is a floor applied after the thinking clamp."""

    @pytest.mark.parametrize(
        "bench_cls, thinking, override, expected",
        [
            (MMLUBenchmark, False, None, 128),
            (LiveCodeBenchBenchmark, True, None, 16384),
            # Lifts the thinking cap (32768) and thinking-off defaults.
            (LiveCodeBenchBenchmark, True, 65536, 65536),
            (MMLUBenchmark, False, 4096, 4096),
            # Never lowers a benchmark's own budget.
            (LiveCodeBenchBenchmark, False, 8192, 16384),
        ],
    )
    def test_question_max_tokens(self, bench_cls, thinking, override, expected):
        engine = MagicMock(model_type=None)
        assert bench_cls()._question_max_tokens(engine, thinking, override) == expected

    async def test_result_records_limit_of_final_thinking_mode(self):
        sent = []

        class _Engine:
            is_external_api = False
            model_type = None

            async def chat(self, messages, **kwargs):
                sent.append(kwargs["max_tokens"])
                return GenerationOutput(
                    text="<think>x</think>The answer is A", finish_reason="stop"
                )

        class _Bench(MMLUBenchmark):
            def format_prompt(self, item):
                return [{"role": "user", "content": item["id"]}]

        items = [{"id": "q0", "answer": "A"}, {"id": "q1", "answer": "A"}]
        result = await _Bench().run(_Engine(), items, max_tokens_override=300)
        # The probe switches to thinking, so the 8192 thinking floor wins.
        assert result.thinking_used is True
        assert result.max_tokens == 8192
        assert sent[0] == 300
        assert sent[-1] == 8192


class TestExternalEvalDiagnostics:
    @staticmethod
    def _item():
        return {
            "question": "Which option is correct?",
            "choices": ["one", "two", "three", "four"],
            "answer": "A",
            "subject": "test",
        }

    async def _run(self, output):
        from unittest.mock import AsyncMock

        from omlx.eval.cmmlu import CMMLUBenchmark

        engine = MagicMock(is_external_api=True, model_type=None)
        engine.chat = AsyncMock(return_value=output)
        result = await CMMLUBenchmark().run(engine, [self._item()], batch_size=1)
        return result, engine

    @pytest.mark.parametrize(
        ("text", "external_status", "expected_status", "correct"),
        [
            ("A", "ok", "correct", True),
            ("B", "ok", "wrong", False),
            ("no option", "ok", "parse_error", False),
            ("", "timeout", "timeout", False),
        ],
    )
    async def test_external_outcomes_are_classified(
        self, text, external_status, expected_status, correct
    ):
        from types import SimpleNamespace

        output = SimpleNamespace(
            text=text,
            external_status=external_status,
            finish_reason="stop",
            reasoning_fields_present=(),
            reasoning_fields_nonempty=(),
            prompt_tokens=11,
            completion_tokens=2,
            error_message="timed out" if external_status == "timeout" else "",
        )
        result, _ = await self._run(output)
        question = result.question_results[0]

        assert question.status == expected_status
        assert question.correct is correct
        assert question.prompt_tokens == 11
        assert question.completion_tokens == 2

    async def test_external_output_does_not_trigger_local_thinking_retry(self):
        from types import SimpleNamespace

        output = SimpleNamespace(
            text="<think>hidden</think>A",
            external_status="ok",
            finish_reason="stop",
            reasoning_fields_present=(),
            reasoning_fields_nonempty=(),
            prompt_tokens=11,
            completion_tokens=2,
            error_message="",
        )
        result, engine = await self._run(output)

        assert result.thinking_used is False
        assert engine.chat.await_count == 1

    def test_missing_extracted_answer_is_parse_error(self):
        from omlx.eval.cmmlu import CMMLUBenchmark

        benchmark = CMMLUBenchmark()
        benchmark.extract_answer = MagicMock(return_value=None)

        predicted, correct, status = benchmark._classify_response(
            "unparseable", self._item(), {"status": "ok"}
        )

        assert predicted == ""
        assert correct is False
        assert status == "parse_error"


@pytest.mark.parametrize(
    "benchmark_name",
    ["humaneval", "livecodebench", "mbpp"],
)
async def test_code_benchmark_custom_runners_accept_diagnostic_result(
    benchmark_name, monkeypatch
):
    from unittest.mock import AsyncMock

    from omlx.eval.humaneval import HumanEvalBenchmark
    from omlx.eval.livecodebench import LiveCodeBenchBenchmark
    from omlx.eval.mbpp import MBPPBenchmark

    benchmark_classes = {
        "humaneval": HumanEvalBenchmark,
        "livecodebench": LiveCodeBenchBenchmark,
        "mbpp": MBPPBenchmark,
    }
    benchmark = benchmark_classes[benchmark_name]()
    monkeypatch.setattr(
        benchmark,
        "format_prompt",
        lambda item: [{"role": "user", "content": "write code"}],
    )
    monkeypatch.setattr(benchmark, "extract_answer", lambda response, item: "code")
    monkeypatch.setattr(benchmark, "check_answer", lambda predicted, item: True)
    engine = MagicMock(is_external_api=False, model_type=None)
    engine.chat = AsyncMock(return_value=MagicMock(text="code"))

    result = await benchmark.run(engine, [{"id": "one"}], batch_size=1)

    assert result.correct_count == 1
    assert result.question_results[0].status is None
