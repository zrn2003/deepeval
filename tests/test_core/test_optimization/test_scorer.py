import pytest

from deepeval.dataset.golden import Golden
from deepeval.metrics import BaseMetric
from deepeval.optimizer.scorer.scorer import Scorer
from deepeval.optimizer.types import PromptConfiguration
from deepeval.test_case import LLMTestCase


class _FixedScoreMetric(BaseMetric):
    def __init__(self, fixed_score: float, threshold: float = 0.5):
        self.fixed_score = fixed_score
        self.threshold = threshold

    def measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        self.score = self.fixed_score
        return self.score

    async def a_measure(
        self, test_case: LLMTestCase, *args, **kwargs
    ) -> float:
        self.score = self.fixed_score
        return self.score

    def is_successful(self) -> bool:
        return self.score is not None and self.score >= self.threshold

    @property
    def __name__(self):
        return "FixedScore"


class _OtherScoreMetric(_FixedScoreMetric):
    @property
    def __name__(self):
        return "OtherScore"


def _make_scorer(metrics) -> Scorer:
    scorer = Scorer.__new__(Scorer)
    scorer.metrics = list(metrics)
    scorer._semaphore = None
    scorer._throttle = 0.0
    scorer.generate = lambda prompts, golden: "out"

    async def _a_generate(prompts, golden):
        return "out"

    scorer.a_generate = _a_generate
    scorer._golden_to_test_case = lambda golden, actual: LLMTestCase(
        input=golden.input, actual_output=actual
    )
    return scorer


def test_score_one_averages_multiple_same_class_metrics():
    golden = Golden(input="q")
    config = PromptConfiguration.new(prompts={})

    forward = _make_scorer(
        [_FixedScoreMetric(1.0), _FixedScoreMetric(0.4)]
    )._score_one(config, golden)
    reversed_order = _make_scorer(
        [_FixedScoreMetric(0.4), _FixedScoreMetric(1.0)]
    )._score_one(config, golden)

    assert forward == pytest.approx(0.7)
    assert reversed_order == pytest.approx(0.7)


@pytest.mark.asyncio
async def test_a_score_one_averages_multiple_same_class_metrics():
    golden = Golden(input="q")
    config = PromptConfiguration.new(prompts={})

    forward = await _make_scorer(
        [_FixedScoreMetric(1.0), _FixedScoreMetric(0.4)]
    )._a_score_one(config, golden)
    reversed_order = await _make_scorer(
        [_FixedScoreMetric(0.4), _FixedScoreMetric(1.0)]
    )._a_score_one(config, golden)

    assert forward == pytest.approx(0.7)
    assert reversed_order == pytest.approx(0.7)


@pytest.mark.asyncio
async def test_score_one_handles_distinct_classes_and_empty_metrics():
    golden = Golden(input="q")
    config = PromptConfiguration.new(prompts={})

    mixed_sync = _make_scorer(
        [_FixedScoreMetric(0.9), _OtherScoreMetric(0.3)]
    )._score_one(config, golden)
    mixed_async = await _make_scorer(
        [_FixedScoreMetric(0.9), _OtherScoreMetric(0.3)]
    )._a_score_one(config, golden)

    assert mixed_sync == pytest.approx(0.6)
    assert mixed_async == pytest.approx(0.6)

    assert _make_scorer([])._score_one(config, golden) == 0.0
    assert await _make_scorer([])._a_score_one(config, golden) == 0.0
