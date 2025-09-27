#!/usr/bin/env python3
"""
LLM Jury - Main entry point for the application.
A comprehensive evaluation framework for comparing LLM responses.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.cli import cli

if __name__ == '__main__':
    cli()
