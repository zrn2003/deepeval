import itertools
import random
import pytest

from deepeval.metrics import ToolCorrectnessMetric
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase, ToolCall, ToolCallParams


class _StubLLM(DeepEvalBaseLLM):
    def load_model(self):
        return self

    def generate(self, prompt, schema=None):
        raise AssertionError("LLM should not be called in deterministic tests")

    async def a_generate(self, prompt, schema=None):
        raise AssertionError("LLM should not be called in deterministic tests")

    def get_model_name(self):
        return "stub"


def _book(**params) -> ToolCall:
    return ToolCall(name="book", input_parameters=params)


def _measure(expected, called) -> float:
    metric = ToolCorrectnessMetric(
        model=_StubLLM(),
        async_mode=False,
        evaluation_params=[ToolCallParams.INPUT_PARAMETERS],
    )
    metric.measure(
        LLMTestCase(
            input="x",
            actual_output="x",
            tools_called=called,
            expected_tools=expected,
        ),
        _show_indicator=False,
    )
    return metric.score


def test_unordered_matching_is_invariant_to_expected_tools_order():
    expected = [_book(a=1, b=1, c=1), _book(a=1, b=1, c=2)]
    called = [_book(a=1, b=1, c=2), _book(a=1, b=5, c=5)]

    forward = _measure(expected, called)
    reversed_expected = _measure(list(reversed(expected)), called)
    reversed_called = _measure(expected, list(reversed(called)))

    assert forward == pytest.approx(2 / 3)
    assert reversed_expected == pytest.approx(2 / 3)
    assert reversed_called == pytest.approx(2 / 3)


def test_unordered_matching_fewer_called_than_expected():
    expected = [_book(a=1, b=1, c=1), _book(a=1, b=1, c=2)]
    called = [_book(a=1, b=1, c=2)]

    assert _measure(expected, called) == pytest.approx(0.5)
    assert _measure(list(reversed(expected)), called) == pytest.approx(0.5)


def test_unordered_matching_more_called_than_expected():
    expected = [_book(a=1, b=1, c=2)]
    called = [_book(a=1, b=5, c=5), _book(a=1, b=1, c=2)]

    assert _measure(expected, called) == pytest.approx(1.0)


def test_unordered_matching_empty_lists():
    assert _measure([], []) == 1.0
    assert _measure([], [_book(a=1)]) == 0.0
    assert _measure([_book(a=1)], []) == 0.0


def test_max_weight_bipartite_matching_matches_bruteforce():
    rng = random.Random(42)
    for _ in range(200):
        rows = rng.randint(1, 5)
        cols = rng.randint(1, 5)
        weights = [
            [round(rng.random(), 4) for _ in range(cols)] for _ in range(rows)
        ]

        # Brute-force optimal one-to-one matching over min(rows, cols) pairs
        if rows <= cols:
            brute = max(
                sum(weights[i][perm[i]] for i in range(rows))
                for perm in itertools.permutations(range(cols), rows)
            )
        else:
            brute = max(
                sum(weights[perm[j]][j] for j in range(cols))
                for perm in itertools.permutations(range(rows), cols)
            )

        got = ToolCorrectnessMetric._max_weight_bipartite_matching(weights)
        assert got == pytest.approx(brute, abs=1e-9)
