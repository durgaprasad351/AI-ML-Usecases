"""
Test cases for dataset management.
"""

import pytest
import tempfile
import json
import csv
from pathlib import Path
from src.dataset import DatasetManager


@pytest.fixture
def dataset_manager():
    """Create dataset manager instance."""
    return DatasetManager()


@pytest.fixture
def sample_data():
    """Sample dataset data."""
    return [
        {"prompt": "Test prompt 1", "system_message": "System message 1"},
        {"prompt": "Test prompt 2", "system_message": "System message 2"},
        {"prompt": "Test prompt 3", "system_message": "System message 3"}
    ]


def test_list_available_datasets(dataset_manager):
    """Test listing available datasets."""
    datasets = dataset_manager.list_available_datasets()
    
    assert isinstance(datasets, list)
    assert len(datasets) > 0
    assert "creative_writing" in datasets
    assert "code_generation" in datasets
    assert "qa_technical" in datasets


def test_get_sample_dataset(dataset_manager):
    """Test getting sample dataset."""
    dataset = dataset_manager.get_sample_dataset("creative_writing")
    
    assert isinstance(dataset, list)
    assert len(dataset) > 0
    assert all("prompt" in item for item in dataset)
    assert all("system_message" in item for item in dataset)


def test_get_invalid_sample_dataset(dataset_manager):
    """Test getting invalid sample dataset."""
    with pytest.raises(ValueError):
        dataset_manager.get_sample_dataset("invalid_dataset")


def test_load_json_dataset(dataset_manager, sample_data):
    """Test loading JSON dataset."""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        json.dump(sample_data, f)
        temp_path = f.name
    
    try:
        loaded_data = dataset_manager.load_dataset(temp_path)
        assert loaded_data == sample_data
    finally:
        Path(temp_path).unlink()


def test_load_csv_dataset(dataset_manager, sample_data):
    """Test loading CSV dataset."""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False, newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['prompt', 'system_message'])
        writer.writeheader()
        writer.writerows(sample_data)
        temp_path = f.name
    
    try:
        loaded_data = dataset_manager.load_dataset(temp_path)
        assert len(loaded_data) == len(sample_data)
        assert all("prompt" in item for item in loaded_data)
    finally:
        Path(temp_path).unlink()


def test_load_nonexistent_dataset(dataset_manager):
    """Test loading nonexistent dataset."""
    with pytest.raises(FileNotFoundError):
        dataset_manager.load_dataset("nonexistent.json")


def test_load_unsupported_format(dataset_manager):
    """Test loading unsupported format."""
    with tempfile.NamedTemporaryFile(suffix='.txt', delete=False) as f:
        temp_path = f.name
    
    try:
        with pytest.raises(ValueError):
            dataset_manager.load_dataset(temp_path)
    finally:
        Path(temp_path).unlink()


def test_create_custom_dataset(dataset_manager):
    """Test creating custom dataset."""
    prompts = ["Prompt 1", "Prompt 2", "Prompt 3"]
    system_messages = ["System 1", "System 2", "System 3"]
    
    dataset = dataset_manager.create_custom_dataset(prompts, system_messages)
    
    assert len(dataset) == 3
    assert all("prompt" in item for item in dataset)
    assert all("system_message" in item for item in dataset)
    assert dataset[0]["prompt"] == "Prompt 1"
    assert dataset[0]["system_message"] == "System 1"


def test_create_custom_dataset_without_system_messages(dataset_manager):
    """Test creating custom dataset without system messages."""
    prompts = ["Prompt 1", "Prompt 2"]
    
    dataset = dataset_manager.create_custom_dataset(prompts)
    
    assert len(dataset) == 2
    assert all("prompt" in item for item in dataset)
    assert all("system_message" not in item for item in dataset)


def test_save_json_dataset(dataset_manager, sample_data):
    """Test saving JSON dataset."""
    with tempfile.TemporaryDirectory() as temp_dir:
        file_path = Path(temp_dir) / "test.json"
        dataset_manager.save_dataset(sample_data, str(file_path))
        
        assert file_path.exists()
        with open(file_path, 'r') as f:
            loaded_data = json.load(f)
        assert loaded_data == sample_data


def test_save_csv_dataset(dataset_manager, sample_data):
    """Test saving CSV dataset."""
    with tempfile.TemporaryDirectory() as temp_dir:
        file_path = Path(temp_dir) / "test.csv"
        dataset_manager.save_dataset(sample_data, str(file_path))
        
        assert file_path.exists()
        with open(file_path, 'r') as f:
            reader = csv.DictReader(f)
            loaded_data = list(reader)
        assert len(loaded_data) == len(sample_data)


def test_save_unsupported_format(dataset_manager, sample_data):
    """Test saving unsupported format."""
    with pytest.raises(ValueError):
        dataset_manager.save_dataset(sample_data, "test.txt")


def test_creative_writing_dataset(dataset_manager):
    """Test creative writing dataset content."""
    dataset = dataset_manager.get_sample_dataset("creative_writing")
    
    assert len(dataset) > 0
    assert all("prompt" in item for item in dataset)
    assert all("system_message" in item for item in dataset)
    assert all("creative" in item["system_message"].lower() for item in dataset)


def test_code_generation_dataset(dataset_manager):
    """Test code generation dataset content."""
    dataset = dataset_manager.get_sample_dataset("code_generation")
    
    assert len(dataset) > 0
    assert all("prompt" in item for item in dataset)
    assert all("system_message" in item for item in dataset)
    assert all("python" in item["system_message"].lower() for item in dataset)


def test_qa_technical_dataset(dataset_manager):
    """Test Q&A technical dataset content."""
    dataset = dataset_manager.get_sample_dataset("qa_technical")
    
    assert len(dataset) > 0
    assert all("prompt" in item for item in dataset)
    assert all("system_message" in item for item in dataset)
    assert all("technical" in item["system_message"].lower() for item in dataset)


def test_reasoning_dataset(dataset_manager):
    """Test reasoning dataset content."""
    dataset = dataset_manager.get_sample_dataset("reasoning")
    
    assert len(dataset) > 0
    assert all("prompt" in item for item in dataset)
    assert all("system_message" in item for item in dataset)
    assert all("reasoning" in item["system_message"].lower() for item in dataset)


def test_summarization_dataset(dataset_manager):
    """Test summarization dataset content."""
    dataset = dataset_manager.get_sample_dataset("summarization")
    
    assert len(dataset) > 0
    assert all("prompt" in item for item in dataset)
    assert all("system_message" in item for item in dataset)
    assert all("summarization" in item["system_message"].lower() for item in dataset)


if __name__ == "__main__":
    pytest.main([__file__])
