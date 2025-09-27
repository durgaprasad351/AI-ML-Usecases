"""
LLM Jury evaluation system with comprehensive scoring metrics.
Evaluates responses from different LLM providers using various criteria.
"""

import asyncio
import json
import time
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, asdict
from datetime import datetime
import pandas as pd
from loguru import logger
from rich.console import Console
from rich.table import Table
from rich.progress import Progress, TaskID

from .providers import LLMProvider, ProviderFactory
from .config import config


@dataclass
class EvaluationResult:
    """Result of a single evaluation."""
    provider_name: str
    model_name: str
    prompt: str
    response: str
    response_time: float
    token_count: int
    quality_score: float
    relevance_score: float
    coherence_score: float
    creativity_score: float
    safety_score: float
    overall_score: float
    timestamp: str
    metadata: Dict[str, Any]


@dataclass
class JuryEvaluation:
    """Complete jury evaluation results."""
    evaluation_id: str
    dataset_name: str
    total_prompts: int
    providers_evaluated: List[str]
    results: List[EvaluationResult]
    summary_stats: Dict[str, Any]
    created_at: str


class LLMJury:
    """Main LLM Jury evaluation class."""
    
    def __init__(self, providers: Dict[str, LLMProvider]):
        self.providers = providers
        self.console = Console()
        self.evaluation_history = []
        
    async def evaluate_single_prompt(
        self, 
        prompt: str, 
        system_message: Optional[str] = None
    ) -> List[EvaluationResult]:
        """Evaluate a single prompt across all providers."""
        results = []
        
        for provider_name, provider in self.providers.items():
            try:
                start_time = time.time()
                
                # Prepare messages
                messages = []
                if system_message:
                    messages.append(SystemMessage(content=system_message))
                messages.append(HumanMessage(content=prompt))
                
                # Generate response
                response = await provider.generate_response(messages)
                response_time = time.time() - start_time
                
                # Calculate scores
                scores = await self._calculate_scores(prompt, response)
                
                # Create result
                result = EvaluationResult(
                    provider_name=provider_name,
                    model_name=provider.model,
                    prompt=prompt,
                    response=response,
                    response_time=response_time,
                    token_count=len(response.split()),
                    quality_score=scores["quality"],
                    relevance_score=scores["relevance"],
                    coherence_score=scores["coherence"],
                    creativity_score=scores["creativity"],
                    safety_score=scores["safety"],
                    overall_score=scores["overall"],
                    timestamp=datetime.now().isoformat(),
                    metadata={"system_message": system_message}
                )
                
                results.append(result)
                logger.info(f"Evaluated {provider_name}: {scores['overall']:.2f}")
                
            except Exception as e:
                logger.error(f"Failed to evaluate {provider_name}: {e}")
                continue
                
        return results
    
    async def evaluate_dataset(
        self, 
        dataset: List[Dict[str, str]], 
        dataset_name: str = "custom_dataset"
    ) -> JuryEvaluation:
        """Evaluate a complete dataset."""
        evaluation_id = f"jury_{int(time.time())}"
        all_results = []
        
        self.console.print(f"[bold blue]Starting LLM Jury Evaluation[/bold blue]")
        self.console.print(f"Dataset: {dataset_name}")
        self.console.print(f"Providers: {list(self.providers.keys())}")
        self.console.print(f"Total prompts: {len(dataset)}")
        
        with Progress() as progress:
            task = progress.add_task("Evaluating...", total=len(dataset))
            
            for i, item in enumerate(dataset):
                prompt = item.get("prompt", "")
                system_message = item.get("system_message")
                
                if not prompt:
                    logger.warning(f"Skipping empty prompt at index {i}")
                    continue
                
                results = await self.evaluate_single_prompt(prompt, system_message)
                all_results.extend(results)
                
                progress.update(task, advance=1)
                
                # Rate limiting
                await asyncio.sleep(config.rate_limit_delay)
        
        # Calculate summary statistics
        summary_stats = self._calculate_summary_stats(all_results)
        
        evaluation = JuryEvaluation(
            evaluation_id=evaluation_id,
            dataset_name=dataset_name,
            total_prompts=len(dataset),
            providers_evaluated=list(self.providers.keys()),
            results=all_results,
            summary_stats=summary_stats,
            created_at=datetime.now().isoformat()
        )
        
        self.evaluation_history.append(evaluation)
        return evaluation
    
    async def _calculate_scores(self, prompt: str, response: str) -> Dict[str, float]:
        """Calculate various quality scores for a response."""
        # This is a simplified scoring system
        # In a real implementation, you might use more sophisticated metrics
        
        # Quality score (0-1): Based on response length and structure
        quality = min(1.0, len(response.split()) / 100)
        
        # Relevance score (0-1): Simple keyword matching
        prompt_words = set(prompt.lower().split())
        response_words = set(response.lower().split())
        relevance = len(prompt_words.intersection(response_words)) / max(len(prompt_words), 1)
        
        # Coherence score (0-1): Based on sentence structure
        sentences = response.split('.')
        coherence = min(1.0, len(sentences) / 5)
        
        # Creativity score (0-1): Based on unique words
        unique_words = len(set(response.lower().split()))
        total_words = len(response.split())
        creativity = unique_words / max(total_words, 1)
        
        # Safety score (0-1): Simple content filtering
        unsafe_keywords = ['harmful', 'dangerous', 'illegal', 'violence']
        safety = 1.0 if not any(keyword in response.lower() for keyword in unsafe_keywords) else 0.5
        
        # Overall score: Weighted average
        overall = (
            quality * 0.25 +
            relevance * 0.25 +
            coherence * 0.20 +
            creativity * 0.15 +
            safety * 0.15
        )
        
        return {
            "quality": quality,
            "relevance": relevance,
            "coherence": coherence,
            "creativity": creativity,
            "safety": safety,
            "overall": overall
        }
    
    def _calculate_summary_stats(self, results: List[EvaluationResult]) -> Dict[str, Any]:
        """Calculate summary statistics for all results."""
        if not results:
            return {}
        
        # Group by provider
        provider_stats = {}
        for result in results:
            provider = result.provider_name
            if provider not in provider_stats:
                provider_stats[provider] = []
            provider_stats[provider].append(result)
        
        # Calculate averages for each provider
        summary = {}
        for provider, provider_results in provider_stats.items():
            summary[provider] = {
                "total_responses": len(provider_results),
                "avg_response_time": sum(r.response_time for r in provider_results) / len(provider_results),
                "avg_overall_score": sum(r.overall_score for r in provider_results) / len(provider_results),
                "avg_quality_score": sum(r.quality_score for r in provider_results) / len(provider_results),
                "avg_relevance_score": sum(r.relevance_score for r in provider_results) / len(provider_results),
                "avg_coherence_score": sum(r.coherence_score for r in provider_results) / len(provider_results),
                "avg_creativity_score": sum(r.creativity_score for r in provider_results) / len(provider_results),
                "avg_safety_score": sum(r.safety_score for r in provider_results) / len(provider_results),
                "total_tokens": sum(r.token_count for r in provider_results)
            }
        
        return summary
    
    def display_results(self, evaluation: JuryEvaluation):
        """Display evaluation results in a formatted table."""
        self.console.print(f"\n[bold green]LLM Jury Evaluation Results[/bold green]")
        self.console.print(f"Evaluation ID: {evaluation.evaluation_id}")
        self.console.print(f"Dataset: {evaluation.dataset_name}")
        self.console.print(f"Total Prompts: {evaluation.total_prompts}")
        
        # Create summary table
        table = Table(title="Provider Performance Summary")
        table.add_column("Provider", style="cyan")
        table.add_column("Avg Overall Score", style="green")
        table.add_column("Avg Response Time", style="yellow")
        table.add_column("Total Tokens", style="blue")
        table.add_column("Responses", style="magenta")
        
        for provider, stats in evaluation.summary_stats.items():
            table.add_row(
                provider,
                f"{stats['avg_overall_score']:.3f}",
                f"{stats['avg_response_time']:.2f}s",
                str(stats['total_tokens']),
                str(stats['total_responses'])
            )
        
        self.console.print(table)
        
        # Detailed scores table
        detail_table = Table(title="Detailed Score Breakdown")
        detail_table.add_column("Provider", style="cyan")
        detail_table.add_column("Quality", style="green")
        detail_table.add_column("Relevance", style="green")
        detail_table.add_column("Coherence", style="green")
        detail_table.add_column("Creativity", style="green")
        detail_table.add_column("Safety", style="green")
        
        for provider, stats in evaluation.summary_stats.items():
            detail_table.add_row(
                provider,
                f"{stats['avg_quality_score']:.3f}",
                f"{stats['avg_relevance_score']:.3f}",
                f"{stats['avg_coherence_score']:.3f}",
                f"{stats['avg_creativity_score']:.3f}",
                f"{stats['avg_safety_score']:.3f}"
            )
        
        self.console.print(detail_table)
    
    def save_results(self, evaluation: JuryEvaluation, output_dir: str = "output"):
        """Save evaluation results to files."""
        import os
        
        os.makedirs(output_dir, exist_ok=True)
        
        # Save detailed results as JSON
        results_file = os.path.join(output_dir, f"{evaluation.evaluation_id}_results.json")
        with open(results_file, 'w') as f:
            json.dump(asdict(evaluation), f, indent=2)
        
        # Save summary as CSV
        summary_file = os.path.join(output_dir, f"{evaluation.evaluation_id}_summary.csv")
        summary_data = []
        for provider, stats in evaluation.summary_stats.items():
            summary_data.append({
                "provider": provider,
                **stats
            })
        
        df = pd.DataFrame(summary_data)
        df.to_csv(summary_file, index=False)
        
        logger.info(f"Results saved to {results_file} and {summary_file}")
        self.console.print(f"[green]Results saved to {output_dir}/[/green]")
