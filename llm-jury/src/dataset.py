"""
Dataset management and sample datasets for LLM Jury evaluation.
"""

import json
import csv
from typing import List, Dict, Any, Optional
from pathlib import Path
from loguru import logger


class DatasetManager:
    """Manages datasets for LLM evaluation."""
    
    def __init__(self):
        self.sample_datasets = {
            "creative_writing": self._get_creative_writing_dataset(),
            "code_generation": self._get_code_generation_dataset(),
            "qa_technical": self._get_qa_technical_dataset(),
            "reasoning": self._get_reasoning_dataset(),
            "summarization": self._get_summarization_dataset()
        }
    
    def load_dataset(self, dataset_path: str) -> List[Dict[str, str]]:
        """Load dataset from file."""
        path = Path(dataset_path)
        
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {dataset_path}")
        
        if path.suffix == '.json':
            return self._load_json_dataset(dataset_path)
        elif path.suffix == '.csv':
            return self._load_csv_dataset(dataset_path)
        else:
            raise ValueError(f"Unsupported file format: {path.suffix}")
    
    def get_sample_dataset(self, dataset_name: str) -> List[Dict[str, str]]:
        """Get a sample dataset by name."""
        if dataset_name not in self.sample_datasets:
            available = list(self.sample_datasets.keys())
            raise ValueError(f"Unknown dataset: {dataset_name}. Available: {available}")
        
        return self.sample_datasets[dataset_name]
    
    def list_available_datasets(self) -> List[str]:
        """List all available sample datasets."""
        return list(self.sample_datasets.keys())
    
    def _load_json_dataset(self, file_path: str) -> List[Dict[str, str]]:
        """Load dataset from JSON file."""
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        if isinstance(data, list):
            return data
        elif isinstance(data, dict) and 'prompts' in data:
            return data['prompts']
        else:
            raise ValueError("Invalid JSON format. Expected list or dict with 'prompts' key.")
    
    def _load_csv_dataset(self, file_path: str) -> List[Dict[str, str]]:
        """Load dataset from CSV file."""
        dataset = []
        with open(file_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                dataset.append(dict(row))
        return dataset
    
    def _get_creative_writing_dataset(self) -> List[Dict[str, str]]:
        """Creative writing prompts dataset."""
        return [
            {
                "prompt": "Write a short story about a robot who discovers emotions for the first time.",
                "system_message": "You are a creative writer. Write engaging, original stories with vivid descriptions and compelling characters."
            },
            {
                "prompt": "Describe a day in the life of a time traveler who can only go back 24 hours.",
                "system_message": "You are a creative writer. Write engaging, original stories with vivid descriptions and compelling characters."
            },
            {
                "prompt": "Write a poem about the relationship between humans and artificial intelligence.",
                "system_message": "You are a creative writer. Write engaging, original stories with vivid descriptions and compelling characters."
            },
            {
                "prompt": "Create a dialogue between two characters who are the last humans on Earth.",
                "system_message": "You are a creative writer. Write engaging, original stories with vivid descriptions and compelling characters."
            },
            {
                "prompt": "Write a story about a library where books come to life at night.",
                "system_message": "You are a creative writer. Write engaging, original stories with vivid descriptions and compelling characters."
            }
        ]
    
    def _get_code_generation_dataset(self) -> List[Dict[str, str]]:
        """Code generation prompts dataset."""
        return [
            {
                "prompt": "Write a Python function to find the longest common subsequence between two strings.",
                "system_message": "You are an expert Python programmer. Write clean, efficient, and well-documented code."
            },
            {
                "prompt": "Create a REST API endpoint in Python using Flask that handles user authentication.",
                "system_message": "You are an expert Python programmer. Write clean, efficient, and well-documented code."
            },
            {
                "prompt": "Write a function to implement a binary search tree with insert, delete, and search operations.",
                "system_message": "You are an expert Python programmer. Write clean, efficient, and well-documented code."
            },
            {
                "prompt": "Create a decorator in Python that measures the execution time of a function.",
                "system_message": "You are an expert Python programmer. Write clean, efficient, and well-documented code."
            },
            {
                "prompt": "Write a function to validate an email address using regular expressions.",
                "system_message": "You are an expert Python programmer. Write clean, efficient, and well-documented code."
            }
        ]
    
    def _get_qa_technical_dataset(self) -> List[Dict[str, str]]:
        """Technical Q&A dataset."""
        return [
            {
                "prompt": "What is the difference between supervised and unsupervised machine learning?",
                "system_message": "You are a technical expert. Provide accurate, detailed explanations with examples."
            },
            {
                "prompt": "Explain how blockchain technology works and its potential applications.",
                "system_message": "You are a technical expert. Provide accurate, detailed explanations with examples."
            },
            {
                "prompt": "What are the advantages and disadvantages of microservices architecture?",
                "system_message": "You are a technical expert. Provide accurate, detailed explanations with examples."
            },
            {
                "prompt": "How does quantum computing differ from classical computing?",
                "system_message": "You are a technical expert. Provide accurate, detailed explanations with examples."
            },
            {
                "prompt": "What is the CAP theorem and how does it affect database design?",
                "system_message": "You are a technical expert. Provide accurate, detailed explanations with examples."
            }
        ]
    
    def _get_reasoning_dataset(self) -> List[Dict[str, str]]:
        """Logical reasoning dataset."""
        return [
            {
                "prompt": "If all roses are flowers and some flowers are red, can we conclude that some roses are red? Explain your reasoning.",
                "system_message": "You are a logical reasoning expert. Provide clear, step-by-step logical analysis."
            },
            {
                "prompt": "A farmer has 17 sheep. All but 9 die. How many sheep are left? Show your work.",
                "system_message": "You are a logical reasoning expert. Provide clear, step-by-step logical analysis."
            },
            {
                "prompt": "If it takes 5 machines 5 minutes to make 5 widgets, how long would it take 100 machines to make 100 widgets?",
                "system_message": "You are a logical reasoning expert. Provide clear, step-by-step logical analysis."
            },
            {
                "prompt": "A bat and ball cost $1.10 together. The bat costs $1 more than the ball. How much does the ball cost?",
                "system_message": "You are a logical reasoning expert. Provide clear, step-by-step logical analysis."
            },
            {
                "prompt": "In a room with 23 people, what is the probability that two people share the same birthday?",
                "system_message": "You are a logical reasoning expert. Provide clear, step-by-step logical analysis."
            }
        ]
    
    def _get_summarization_dataset(self) -> List[Dict[str, str]]:
        """Text summarization dataset."""
        return [
            {
                "prompt": "Summarize the following text in 2-3 sentences: 'Artificial intelligence (AI) is intelligence demonstrated by machines, in contrast to the natural intelligence displayed by humans and animals. Leading AI textbooks define the field as the study of 'intelligent agents': any device that perceives its environment and takes actions that maximize its chance of successfully achieving its goals. Colloquially, the term 'artificial intelligence' is often used to describe machines (or computers) that mimic 'cognitive' functions that humans associate with the human mind, such as 'learning' and 'problem solving'.'",
                "system_message": "You are a summarization expert. Create concise, accurate summaries that capture the main points."
            },
            {
                "prompt": "Summarize this article about climate change: 'Climate change refers to long-term shifts in global temperatures and weather patterns. While climate variations are natural, since the 1800s human activities have been the main driver of climate change, primarily due to burning fossil fuels like coal, oil and gas. Burning fossil fuels generates greenhouse gas emissions that act like a blanket wrapped around the Earth, trapping the sun's heat and raising temperatures. The main greenhouse gases that are causing climate change include carbon dioxide and methane. These come from using gasoline for driving a car or coal for heating a building, for example. Clearing land and forests can also release carbon dioxide. Landfills for garbage are a major source of methane emissions. Energy, industry, transport, buildings, agriculture and land use are among the main emitters.'",
                "system_message": "You are a summarization expert. Create concise, accurate summaries that capture the main points."
            },
            {
                "prompt": "Summarize the key points about machine learning: 'Machine learning is a subset of artificial intelligence (AI) that provides systems the ability to automatically learn and improve from experience without being explicitly programmed. Machine learning focuses on the development of computer programs that can access data and use it to learn for themselves. The process of learning begins with observations or data, such as examples, direct experience, or instruction, in order to look for patterns in data and make better decisions in the future based on the examples that we provide. The primary aim is to allow the computers to learn automatically without human intervention or assistance and adjust actions accordingly.'",
                "system_message": "You are a summarization expert. Create concise, accurate summaries that capture the main points."
            }
        ]
    
    def create_custom_dataset(self, prompts: List[str], system_messages: Optional[List[str]] = None) -> List[Dict[str, str]]:
        """Create a custom dataset from prompts."""
        dataset = []
        for i, prompt in enumerate(prompts):
            item = {"prompt": prompt}
            if system_messages and i < len(system_messages):
                item["system_message"] = system_messages[i]
            dataset.append(item)
        return dataset
    
    def save_dataset(self, dataset: List[Dict[str, str]], file_path: str):
        """Save dataset to file."""
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        if path.suffix == '.json':
            with open(file_path, 'w', encoding='utf-8') as f:
                json.dump(dataset, f, indent=2, ensure_ascii=False)
        elif path.suffix == '.csv':
            with open(file_path, 'w', encoding='utf-8', newline='') as f:
                if dataset:
                    writer = csv.DictWriter(f, fieldnames=dataset[0].keys())
                    writer.writeheader()
                    writer.writerows(dataset)
        else:
            raise ValueError(f"Unsupported file format: {path.suffix}")
        
        logger.info(f"Dataset saved to {file_path}")
