"""
Test cases for LLM Jury evaluator.
"""

import pytest
import asyncio
from unittest.mock import Mock, AsyncMock, patch
from src.evaluator import LLMJury, EvaluationResult, JuryEvaluation
from src.providers import LLMProvider


class MockProvider(LLMProvider):
    """Mock provider for testing."""
    
    def __init__(self, name: str, model: str, response: str = "Test response"):
        super().__init__(name, model)
        self.response = response
        self.llm = Mock()
    
    def initialize(self):
        pass
    
    async def generate_response(self, messages, **kwargs):
        return self.response


@pytest.fixture
def mock_providers():
    """Create mock providers for testing."""
    return {
        "openai": MockProvider("OpenAI", "gpt-4", "OpenAI response"),
        "anthropic": MockProvider("Anthropic", "claude-3", "Anthropic response"),
        "google": MockProvider("Google", "gemini-pro", "Google response")
    }


@pytest.fixture
def sample_dataset():
    """Sample dataset for testing."""
    return [
        {"prompt": "Test prompt 1", "system_message": "System message 1"},
        {"prompt": "Test prompt 2", "system_message": "System message 2"}
    ]


@pytest.mark.asyncio
async def test_evaluate_single_prompt(mock_providers, sample_dataset):
    """Test single prompt evaluation."""
    jury = LLMJury(mock_providers)
    
    results = await jury.evaluate_single_prompt(
        "Test prompt",
        "Test system message"
    )
    
    assert len(results) == 3  # One for each provider
    assert all(isinstance(result, EvaluationResult) for result in results)
    assert all(result.prompt == "Test prompt" for result in results)
    assert all(result.response in ["OpenAI response", "Anthropic response", "Google response"])


@pytest.mark.asyncio
async def test_evaluate_dataset(mock_providers, sample_dataset):
    """Test dataset evaluation."""
    jury = LLMJury(mock_providers)
    
    evaluation = await jury.evaluate_dataset(sample_dataset, "test_dataset")
    
    assert isinstance(evaluation, JuryEvaluation)
    assert evaluation.dataset_name == "test_dataset"
    assert evaluation.total_prompts == 2
    assert len(evaluation.results) == 6  # 2 prompts × 3 providers
    assert evaluation.providers_evaluated == ["openai", "anthropic", "google"]


def test_calculate_summary_stats(mock_providers):
    """Test summary statistics calculation."""
    jury = LLMJury(mock_providers)
    
    # Create mock results
    results = [
        EvaluationResult(
            provider_name="openai",
            model_name="gpt-4",
            prompt="Test",
            response="Response",
            response_time=1.0,
            token_count=10,
            quality_score=0.8,
            relevance_score=0.9,
            coherence_score=0.7,
            creativity_score=0.6,
            safety_score=1.0,
            overall_score=0.8,
            timestamp="2023-01-01T00:00:00",
            metadata={}
        ),
        EvaluationResult(
            provider_name="openai",
            model_name="gpt-4",
            prompt="Test 2",
            response="Response 2",
            response_time=2.0,
            token_count=20,
            quality_score=0.9,
            relevance_score=0.8,
            coherence_score=0.9,
            creativity_score=0.7,
            safety_score=1.0,
            overall_score=0.86,
            timestamp="2023-01-01T00:00:00",
            metadata={}
        )
    ]
    
    stats = jury._calculate_summary_stats(results)
    
    assert "openai" in stats
    assert stats["openai"]["total_responses"] == 2
    assert stats["openai"]["avg_overall_score"] == 0.83  # (0.8 + 0.86) / 2
    assert stats["openai"]["total_tokens"] == 30  # 10 + 20


@pytest.mark.asyncio
async def test_calculate_scores():
    """Test score calculation."""
    jury = LLMJury({})
    
    scores = await jury._calculate_scores("test prompt", "test response")
    
    assert "quality" in scores
    assert "relevance" in scores
    assert "coherence" in scores
    assert "creativity" in scores
    assert "safety" in scores
    assert "overall" in scores
    
    # All scores should be between 0 and 1
    for score in scores.values():
        assert 0 <= score <= 1


def test_evaluation_result_creation():
    """Test EvaluationResult creation."""
    result = EvaluationResult(
        provider_name="test",
        model_name="test-model",
        prompt="test prompt",
        response="test response",
        response_time=1.0,
        token_count=5,
        quality_score=0.8,
        relevance_score=0.9,
        coherence_score=0.7,
        creativity_score=0.6,
        safety_score=1.0,
        overall_score=0.8,
        timestamp="2023-01-01T00:00:00",
        metadata={}
    )
    
    assert result.provider_name == "test"
    assert result.overall_score == 0.8
    assert result.token_count == 5


def test_jury_evaluation_creation():
    """Test JuryEvaluation creation."""
    evaluation = JuryEvaluation(
        evaluation_id="test_id",
        dataset_name="test_dataset",
        total_prompts=5,
        providers_evaluated=["openai", "anthropic"],
        results=[],
        summary_stats={},
        created_at="2023-01-01T00:00:00"
    )
    
    assert evaluation.evaluation_id == "test_id"
    assert evaluation.dataset_name == "test_dataset"
    assert evaluation.total_prompts == 5
    assert evaluation.providers_evaluated == ["openai", "anthropic"]


@pytest.mark.asyncio
async def test_empty_dataset():
    """Test evaluation with empty dataset."""
    jury = LLMJury(mock_providers)
    
    evaluation = await jury.evaluate_dataset([], "empty_dataset")
    
    assert evaluation.total_prompts == 0
    assert len(evaluation.results) == 0
    assert evaluation.summary_stats == {}


@pytest.mark.asyncio
async def test_provider_failure():
    """Test handling of provider failures."""
    # Create a failing provider
    failing_provider = MockProvider("failing", "test-model", "Test response")
    failing_provider.generate_response = AsyncMock(side_effect=Exception("Provider failed"))
    
    providers = {"failing": failing_provider}
    jury = LLMJury(providers)
    
    # Should not raise exception, but return empty results
    results = await jury.evaluate_single_prompt("test prompt")
    
    assert len(results) == 0


if __name__ == "__main__":
    pytest.main([__file__])
