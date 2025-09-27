"""
Utility functions for LLM Jury project.
Includes logging setup, error handling, and helper functions.
"""

import os
import sys
import logging
from pathlib import Path
from typing import Any, Dict, Optional
from loguru import logger
import json
from datetime import datetime


def setup_logging(log_level: str = "INFO", log_file: Optional[str] = None):
    """Setup logging configuration for the application."""
    
    # Remove default handler
    logger.remove()
    
    # Console handler
    logger.add(
        sys.stderr,
        level=log_level,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
        colorize=True
    )
    
    # File handler (optional)
    if log_file:
        logger.add(
            log_file,
            level=log_level,
            format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
            rotation="10 MB",
            retention="7 days",
            compression="zip"
        )


def create_output_directory(output_dir: str) -> Path:
    """Create output directory if it doesn't exist."""
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(data: Dict[str, Any], file_path: str) -> None:
    """Save data as JSON file with proper formatting."""
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False, default=str)


def load_json(file_path: str) -> Dict[str, Any]:
    """Load data from JSON file."""
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def format_duration(seconds: float) -> str:
    """Format duration in seconds to human-readable string."""
    if seconds < 60:
        return f"{seconds:.2f}s"
    elif seconds < 3600:
        minutes = int(seconds // 60)
        secs = seconds % 60
        return f"{minutes}m {secs:.1f}s"
    else:
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = seconds % 60
        return f"{hours}h {minutes}m {secs:.1f}s"


def format_tokens(tokens: int) -> str:
    """Format token count to human-readable string."""
    if tokens < 1000:
        return f"{tokens} tokens"
    elif tokens < 1000000:
        return f"{tokens/1000:.1f}K tokens"
    else:
        return f"{tokens/1000000:.1f}M tokens"


def validate_api_key(api_key: str, provider: str) -> bool:
    """Validate API key format (basic validation)."""
    if not api_key or api_key.startswith("your_") or api_key == "":
        return False
    
    # Basic length and format checks
    if len(api_key) < 10:
        return False
    
    return True


def get_system_info() -> Dict[str, Any]:
    """Get system information for debugging."""
    import platform
    import sys
    
    return {
        "platform": platform.platform(),
        "python_version": sys.version,
        "python_executable": sys.executable,
        "working_directory": os.getcwd(),
        "timestamp": datetime.now().isoformat()
    }


class LLMJuryError(Exception):
    """Base exception for LLM Jury errors."""
    pass


class ConfigurationError(LLMJuryError):
    """Configuration-related errors."""
    pass


class ProviderError(LLMJuryError):
    """Provider-related errors."""
    pass


class DatasetError(LLMJuryError):
    """Dataset-related errors."""
    pass


class EvaluationError(LLMJuryError):
    """Evaluation-related errors."""
    pass


def handle_exception(e: Exception, context: str = "") -> None:
    """Handle exceptions with proper logging and user feedback."""
    logger.error(f"Error in {context}: {str(e)}")
    
    # Log system info for debugging
    system_info = get_system_info()
    logger.debug(f"System info: {system_info}")
    
    # Re-raise with context
    if context:
        raise type(e)(f"{context}: {str(e)}") from e
    else:
        raise


def retry_on_failure(max_retries: int = 3, delay: float = 1.0):
    """Decorator for retrying functions on failure."""
    def decorator(func):
        def wrapper(*args, **kwargs):
            last_exception = None
            
            for attempt in range(max_retries):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    last_exception = e
                    if attempt < max_retries - 1:
                        logger.warning(f"Attempt {attempt + 1} failed: {e}. Retrying in {delay}s...")
                        import time
                        time.sleep(delay)
                    else:
                        logger.error(f"All {max_retries} attempts failed")
                        raise last_exception
            
            return None
        return wrapper
    return decorator


def ensure_directory(path: str) -> Path:
    """Ensure directory exists, create if it doesn't."""
    dir_path = Path(path)
    dir_path.mkdir(parents=True, exist_ok=True)
    return dir_path


def clean_filename(filename: str) -> str:
    """Clean filename for safe file system usage."""
    import re
    
    # Remove or replace invalid characters
    cleaned = re.sub(r'[<>:"/\\|?*]', '_', filename)
    cleaned = re.sub(r'\s+', '_', cleaned)
    cleaned = cleaned.strip('._')
    
    # Ensure it's not empty
    if not cleaned:
        cleaned = "unnamed"
    
    return cleaned


def get_timestamp() -> str:
    """Get current timestamp in ISO format."""
    return datetime.now().isoformat()


def format_score(score: float, precision: int = 3) -> str:
    """Format score with specified precision."""
    return f"{score:.{precision}f}"


def calculate_percentage(value: float, total: float) -> float:
    """Calculate percentage with safe division."""
    if total == 0:
        return 0.0
    return (value / total) * 100


def truncate_text(text: str, max_length: int = 100, suffix: str = "...") -> str:
    """Truncate text to specified length with suffix."""
    if len(text) <= max_length:
        return text
    return text[:max_length - len(suffix)] + suffix


def validate_dataset_format(data: list) -> bool:
    """Validate dataset format."""
    if not isinstance(data, list):
        return False
    
    for item in data:
        if not isinstance(item, dict):
            return False
        if 'prompt' not in item:
            return False
        if not isinstance(item['prompt'], str):
            return False
        if not item['prompt'].strip():
            return False
    
    return True


def get_file_size(file_path: str) -> str:
    """Get human-readable file size."""
    size = os.path.getsize(file_path)
    
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size < 1024.0:
            return f"{size:.1f} {unit}"
        size /= 1024.0
    
    return f"{size:.1f} TB"
