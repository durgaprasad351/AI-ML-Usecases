#!/usr/bin/env python3
"""
Example usage scripts for LLM Jury.
Demonstrates various ways to use the framework.
"""

import asyncio
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from src.config import config
from src.providers import ProviderFactory
from src.evaluator import LLMJury
from src.dataset import DatasetManager
from src.utils import setup_logging, handle_exception


async def example_basic_usage():
    """Basic usage example."""
    print("=== Basic Usage Example ===")
    
    try:
        # Initialize providers
        providers = ProviderFactory.create_all_providers(config)
        print(f"Available providers: {list(providers.keys())}")
        
        # Initialize jury
        jury = LLMJury(providers)
        
        # Create simple dataset
        dataset = [
            {"prompt": "Write a haiku about AI", "system_message": "You are a creative writer."},
            {"prompt": "Explain quantum computing", "system_message": "You are a technical expert."}
        ]
        
        # Run evaluation
        evaluation = await jury.evaluate_dataset(dataset, "basic_example")
        
        # Display results
        jury.display_results(evaluation)
        
        print("Basic usage example completed!")
        
    except Exception as e:
        handle_exception(e, "Basic usage example")


async def example_custom_dataset():
    """Custom dataset example."""
    print("\n=== Custom Dataset Example ===")
    
    try:
        # Load custom dataset
        dataset_manager = DatasetManager()
        dataset = dataset_manager.load_dataset("examples/sample_dataset.json")
        
        # Initialize providers and jury
        providers = ProviderFactory.create_all_providers(config)
        jury = LLMJury(providers)
        
        # Run evaluation
        evaluation = await jury.evaluate_dataset(dataset, "custom_example")
        
        # Display results
        jury.display_results(evaluation)
        
        # Save results
        jury.save_results(evaluation, "output")
        
        print("Custom dataset example completed!")
        
    except Exception as e:
        handle_exception(e, "Custom dataset example")


async def example_single_provider():
    """Single provider example."""
    print("\n=== Single Provider Example ===")
    
    try:
        # Create only OpenAI provider
        providers = {"openai": ProviderFactory.create_provider(
            "openai", 
            config.openai_api_key, 
            config.openai_model
        )}
        
        # Initialize jury
        jury = LLMJury(providers)
        
        # Simple prompt
        results = await jury.evaluate_single_prompt(
            "Write a short poem about programming",
            "You are a creative writer."
        )
        
        print(f"Evaluated {len(results)} responses")
        for result in results:
            print(f"Provider: {result.provider_name}")
            print(f"Score: {result.overall_score:.3f}")
            print(f"Response: {result.response[:100]}...")
            print()
        
        print("Single provider example completed!")
        
    except Exception as e:
        handle_exception(e, "Single provider example")


async def example_batch_processing():
    """Batch processing example."""
    print("\n=== Batch Processing Example ===")
    
    try:
        # Create multiple datasets
        datasets = {
            "creative": [
                {"prompt": "Write a story about a time traveler", "system_message": "You are a creative writer."},
                {"prompt": "Create a poem about the ocean", "system_message": "You are a creative writer."}
            ],
            "technical": [
                {"prompt": "Explain blockchain technology", "system_message": "You are a technical expert."},
                {"prompt": "Describe machine learning algorithms", "system_message": "You are a technical expert."}
            ]
        }
        
        # Initialize providers and jury
        providers = ProviderFactory.create_all_providers(config)
        jury = LLMJury(providers)
        
        # Process each dataset
        for dataset_name, dataset in datasets.items():
            print(f"Processing {dataset_name} dataset...")
            evaluation = await jury.evaluate_dataset(dataset, dataset_name)
            jury.display_results(evaluation)
            print()
        
        print("Batch processing example completed!")
        
    except Exception as e:
        handle_exception(e, "Batch processing example")


def example_configuration_check():
    """Configuration check example."""
    print("\n=== Configuration Check Example ===")
    
    try:
        # Check API keys
        api_keys = {
            "OpenAI": config.openai_api_key,
            "Anthropic": config.anthropic_api_key,
            "Google": config.google_api_key
        }
        
        print("API Key Status:")
        for provider, key in api_keys.items():
            if key and not key.startswith("your_"):
                print(f"  ✓ {provider}: Configured")
            else:
                print(f"  ✗ {provider}: Not configured")
        
        # Test provider creation
        try:
            providers = ProviderFactory.create_all_providers(config)
            print(f"\nAvailable providers: {list(providers.keys())}")
        except Exception as e:
            print(f"\nProvider creation failed: {e}")
        
        print("Configuration check completed!")
        
    except Exception as e:
        handle_exception(e, "Configuration check")


async def main():
    """Run all examples."""
    setup_logging("INFO")
    
    print("LLM Jury Examples")
    print("================")
    
    # Configuration check
    example_configuration_check()
    
    # Basic usage
    await example_basic_usage()
    
    # Custom dataset
    await example_custom_dataset()
    
    # Single provider
    await example_single_provider()
    
    # Batch processing
    await example_batch_processing()
    
    print("\nAll examples completed!")


if __name__ == "__main__":
    asyncio.run(main())
