"""
Command-line interface for LLM Jury.
Handles argument parsing and orchestrates the evaluation process.
"""

import asyncio
import sys
from pathlib import Path
from typing import List, Optional
import click
from loguru import logger
from rich.console import Console

from .config import config
from .providers import ProviderFactory
from .evaluator import LLMJury
from .dataset import DatasetManager


console = Console()


@click.group()
@click.option('--verbose', '-v', is_flag=True, help='Enable verbose logging')
@click.option('--output-dir', '-o', default='output', help='Output directory for results')
def cli(verbose: bool, output_dir: str):
    """LLM Jury - Comprehensive LLM evaluation framework."""
    if verbose:
        logger.add(sys.stderr, level="DEBUG")
    else:
        logger.add(sys.stderr, level="INFO")
    
    # Update output directory in config
    config.output_dir = output_dir


@cli.command()
@click.option('--dataset', '-d', help='Dataset name or path to dataset file')
@click.option('--sample-dataset', '-s', 
              type=click.Choice(['creative_writing', 'code_generation', 'qa_technical', 'reasoning', 'summarization']),
              help='Use a sample dataset')
@click.option('--providers', '-p', multiple=True, 
              type=click.Choice(['openai', 'anthropic', 'google']),
              help='LLM providers to evaluate (can specify multiple)')
@click.option('--max-prompts', '-m', type=int, help='Maximum number of prompts to evaluate')
@click.option('--save-results', is_flag=True, default=True, help='Save results to files')
def evaluate(dataset: Optional[str], sample_dataset: Optional[str], 
             providers: List[str], max_prompts: Optional[int], save_results: bool):
    """Run LLM evaluation on a dataset."""
    
    try:
        # Initialize providers
        all_providers = ProviderFactory.create_all_providers(config)
        
        if providers:
            # Filter to requested providers
            filtered_providers = {name: provider for name, provider in all_providers.items() 
                                if name in providers}
            if not filtered_providers:
                console.print("[red]Error: No valid providers found[/red]")
                return
        else:
            filtered_providers = all_providers
        
        if not filtered_providers:
            console.print("[red]Error: No providers available. Check your API keys.[/red]")
            return
        
        # Load dataset
        dataset_manager = DatasetManager()
        
        if sample_dataset:
            dataset_data = dataset_manager.get_sample_dataset(sample_dataset)
            dataset_name = sample_dataset
        elif dataset:
            dataset_data = dataset_manager.load_dataset(dataset)
            dataset_name = Path(dataset).stem
        else:
            console.print("[red]Error: Must specify either --dataset or --sample-dataset[/red]")
            return
        
        # Limit prompts if specified
        if max_prompts and max_prompts < len(dataset_data):
            dataset_data = dataset_data[:max_prompts]
            console.print(f"[yellow]Limited to {max_prompts} prompts[/yellow]")
        
        # Initialize jury
        jury = LLMJury(filtered_providers)
        
        # Run evaluation
        console.print(f"[blue]Starting evaluation with {len(dataset_data)} prompts...[/blue]")
        evaluation = asyncio.run(jury.evaluate_dataset(dataset_data, dataset_name))
        
        # Display results
        jury.display_results(evaluation)
        
        # Save results
        if save_results:
            jury.save_results(evaluation, config.output_dir)
        
        console.print("[green]Evaluation completed![/green]")
        
    except Exception as e:
        logger.error(f"Evaluation failed: {e}")
        console.print(f"[red]Error: {e}[/red]")
        sys.exit(1)


@cli.command()
def list_datasets():
    """List available sample datasets."""
    dataset_manager = DatasetManager()
    datasets = dataset_manager.list_available_datasets()
    
    console.print("[bold blue]Available Sample Datasets:[/bold blue]")
    for dataset in datasets:
        console.print(f"  • {dataset}")
    
    console.print("\n[bold blue]Usage:[/bold blue]")
    console.print("  llm-jury evaluate --sample-dataset <dataset_name>")


@cli.command()
@click.argument('dataset_name')
def show_dataset(dataset_name: str):
    """Show details of a sample dataset."""
    dataset_manager = DatasetManager()
    
    try:
        dataset = dataset_manager.get_sample_dataset(dataset_name)
        console.print(f"[bold blue]Dataset: {dataset_name}[/bold blue]")
        console.print(f"Number of prompts: {len(dataset)}")
        
        for i, item in enumerate(dataset[:3]):  # Show first 3 items
            console.print(f"\n[bold]Prompt {i+1}:[/bold]")
            console.print(f"  {item['prompt']}")
            if 'system_message' in item:
                console.print(f"[dim]System: {item['system_message']}[/dim]")
        
        if len(dataset) > 3:
            console.print(f"\n... and {len(dataset) - 3} more prompts")
            
    except ValueError as e:
        console.print(f"[red]Error: {e}[/red]")


@cli.command()
@click.option('--prompts', '-p', multiple=True, help='Custom prompts to evaluate')
@click.option('--system-message', '-s', help='System message for all prompts')
@click.option('--providers', multiple=True, 
              type=click.Choice(['openai', 'anthropic', 'google']),
              help='LLM providers to evaluate')
def quick_eval(prompts: List[str], system_message: Optional[str], providers: List[str]):
    """Quick evaluation of custom prompts."""
    
    if not prompts:
        console.print("[red]Error: Must provide at least one prompt with --prompts[/red]")
        return
    
    try:
        # Initialize providers
        all_providers = ProviderFactory.create_all_providers(config)
        
        if providers:
            filtered_providers = {name: provider for name, provider in all_providers.items() 
                                if name in providers}
        else:
            filtered_providers = all_providers
        
        if not filtered_providers:
            console.print("[red]Error: No providers available. Check your API keys.[/red]")
            return
        
        # Create dataset
        dataset_manager = DatasetManager()
        dataset = []
        for prompt in prompts:
            item = {"prompt": prompt}
            if system_message:
                item["system_message"] = system_message
            dataset.append(item)
        
        # Initialize jury
        jury = LLMJury(filtered_providers)
        
        # Run evaluation
        console.print(f"[blue]Evaluating {len(prompts)} custom prompts...[/blue]")
        evaluation = asyncio.run(jury.evaluate_dataset(dataset, "custom_prompts"))
        
        # Display results
        jury.display_results(evaluation)
        
        # Save results
        jury.save_results(evaluation, config.output_dir)
        
        console.print("[green]Quick evaluation completed![/green]")
        
    except Exception as e:
        logger.error(f"Quick evaluation failed: {e}")
        console.print(f"[red]Error: {e}[/red]")
        sys.exit(1)


@cli.command()
def check_config():
    """Check configuration and API keys."""
    console.print("[bold blue]Configuration Check[/bold blue]")
    
    # Check API keys
    api_keys = {
        "OpenAI": config.openai_api_key,
        "Anthropic": config.anthropic_api_key,
        "Google": config.google_api_key
    }
    
    for provider, key in api_keys.items():
        if key and key != f"your_{provider.lower()}_api_key_here":
            console.print(f"[green]✓ {provider} API key configured[/green]")
        else:
            console.print(f"[red]✗ {provider} API key not configured[/red]")
    
    # Check providers
    try:
        providers = ProviderFactory.create_all_providers(config)
        console.print(f"\n[green]Available providers: {list(providers.keys())}[/green]")
    except Exception as e:
        console.print(f"[red]Error creating providers: {e}[/red]")


if __name__ == '__main__':
    cli()
