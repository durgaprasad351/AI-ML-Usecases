"""
Configuration management for LLM Jury project.
Handles environment variables and application settings.
"""

import os
from typing import Optional
from pydantic import BaseSettings, Field
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


class LLMJuryConfig(BaseSettings):
    """Configuration class for LLM Jury application."""
    
    # API Keys
    openai_api_key: str = Field(..., env="OPENAI_API_KEY")
    anthropic_api_key: str = Field(..., env="ANTHROPIC_API_KEY")
    google_api_key: str = Field(..., env="GOOGLE_API_KEY")
    
    # Model configurations
    openai_model: str = Field(default="gpt-4-turbo-preview", env="OPENAI_MODEL")
    anthropic_model: str = Field(default="claude-3-sonnet-20240229", env="ANTHROPIC_MODEL")
    google_model: str = Field(default="gemini-pro", env="GOOGLE_MODEL")
    
    # Rate limiting and retry settings
    max_retries: int = Field(default=3, env="MAX_RETRIES")
    request_timeout: int = Field(default=30, env="REQUEST_TIMEOUT")
    rate_limit_delay: float = Field(default=1.0, env="RATE_LIMIT_DELAY")
    
    # Output settings
    output_dir: str = Field(default="output", env="OUTPUT_DIR")
    log_level: str = Field(default="INFO", env="LOG_LEVEL")
    
    class Config:
        env_file = ".env"
        case_sensitive = False


def get_config() -> LLMJuryConfig:
    """Get application configuration."""
    return LLMJuryConfig()


# Global config instance
config = get_config()
