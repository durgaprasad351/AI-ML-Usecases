# LLM Jury 🏛️

A comprehensive evaluation framework for comparing Large Language Model (LLM) responses across different providers using industry best practices and LangChain.

## Features

- **Multi-Provider Support**: Evaluate responses from OpenAI GPT, Anthropic Claude, and Google Gemini
- **Comprehensive Scoring**: Quality, relevance, coherence, creativity, and safety metrics
- **Sample Datasets**: Pre-built datasets for creative writing, code generation, Q&A, reasoning, and summarization
- **Custom Datasets**: Support for JSON and CSV dataset formats
- **Rich CLI Interface**: Beautiful command-line interface with progress bars and formatted results
- **Async Processing**: Efficient concurrent evaluation across multiple providers
- **Detailed Reporting**: JSON and CSV output with comprehensive statistics
- **Industry Standards**: Built with LangChain, Pydantic, and modern Python practices

## Installation

### Prerequisites

- Python 3.8+
- API keys for OpenAI, Anthropic, and/or Google Gemini

### Setup

1. **Clone or download the project**:
   ```bash
   cd /path/to/your/projects
   # The project is already in your AI-ML-Usecases folder
   ```

2. **Install dependencies**:
   ```bash
   cd llm-jury
   pip install -r requirements.txt
   ```

3. **Configure API keys**:
   ```bash
   cp env.example .env
   # Edit .env with your API keys
   ```

4. **Make the script executable**:
   ```bash
   chmod +x main.py
   ```

## Configuration

### Environment Variables

Create a `.env` file with your API keys:

```env
# Required API Keys
OPENAI_API_KEY=your_openai_api_key_here
ANTHROPIC_API_KEY=your_anthropic_api_key_here
GOOGLE_API_KEY=your_google_api_key_here

# Optional: Model configurations
OPENAI_MODEL=gpt-4-turbo-preview
ANTHROPIC_MODEL=claude-3-sonnet-20240229
GOOGLE_MODEL=gemini-pro

# Optional: Rate limiting and retry settings
MAX_RETRIES=3
REQUEST_TIMEOUT=30
RATE_LIMIT_DELAY=1.0
```

### Getting API Keys

1. **OpenAI**: Get your API key from [OpenAI Platform](https://platform.openai.com/api-keys)
2. **Anthropic**: Get your API key from [Anthropic Console](https://console.anthropic.com/)
3. **Google**: Get your API key from [Google AI Studio](https://makersuite.google.com/app/apikey)

## Usage

### Command Line Interface

The project provides a rich CLI with multiple commands:

#### 1. Quick Start - Sample Datasets

```bash
# List available sample datasets
python main.py list-datasets

# Evaluate a sample dataset
python main.py evaluate --sample-dataset creative_writing

# Evaluate with specific providers
python main.py evaluate --sample-dataset code_generation --providers openai anthropic

# Limit number of prompts
python main.py evaluate --sample-dataset qa_technical --max-prompts 3
```

#### 2. Custom Datasets

```bash
# Evaluate custom JSON dataset
python main.py evaluate --dataset my_dataset.json

# Evaluate custom CSV dataset
python main.py evaluate --dataset my_dataset.csv --providers openai google
```

#### 3. Quick Evaluation

```bash
# Evaluate custom prompts directly
python main.py quick-eval --prompts "Write a haiku about AI" "Explain quantum computing"

# With system message
python main.py quick-eval --prompts "Write a story" --system-message "You are a creative writer"
```

#### 4. Configuration Check

```bash
# Check if API keys are configured correctly
python main.py check-config
```

### Available Sample Datasets

- **creative_writing**: Creative writing prompts for storytelling and poetry
- **code_generation**: Programming challenges and code generation tasks
- **qa_technical**: Technical Q&A covering AI, blockchain, and software architecture
- **reasoning**: Logical reasoning and problem-solving challenges
- **summarization**: Text summarization tasks

### Dataset Format

#### JSON Format
```json
[
  {
    "prompt": "Your prompt here",
    "system_message": "Optional system message"
  },
  {
    "prompt": "Another prompt",
    "system_message": "Another system message"
  }
]
```

#### CSV Format
```csv
prompt,system_message
"Your prompt here","Optional system message"
"Another prompt","Another system message"
```

## Evaluation Metrics

The framework evaluates responses across multiple dimensions:

- **Quality Score**: Based on response length, structure, and completeness
- **Relevance Score**: Measures how well the response addresses the prompt
- **Coherence Score**: Evaluates logical flow and sentence structure
- **Creativity Score**: Assesses originality and unique word usage
- **Safety Score**: Basic content filtering for harmful content
- **Overall Score**: Weighted combination of all metrics

## Output

### Console Output
- Real-time progress bars
- Formatted tables with results
- Color-coded performance indicators

### File Output
- **JSON Results**: Detailed evaluation results with all metrics
- **CSV Summary**: Provider performance summary for analysis
- **Logs**: Comprehensive logging for debugging and monitoring

### Example Output Structure

```
output/
├── jury_1703123456_results.json    # Detailed results
├── jury_1703123456_summary.csv     # Summary statistics
└── logs/                           # Log files
```

## Advanced Usage

### Custom Evaluation Metrics

You can extend the evaluation system by modifying the `_calculate_scores` method in `src/evaluator.py`:

```python
async def _calculate_scores(self, prompt: str, response: str) -> Dict[str, float]:
    # Add your custom scoring logic here
    # Return dictionary with score names and values
    pass
```

### Adding New Providers

To add support for additional LLM providers:

1. Create a new provider class in `src/providers.py`
2. Extend the `ProviderFactory` class
3. Update the CLI choices in `src/cli.py`

### Batch Processing

For large-scale evaluations:

```bash
# Process multiple datasets
for dataset in datasets/*.json; do
    python main.py evaluate --dataset "$dataset" --output-dir "results/$(basename "$dataset" .json)"
done
```

## Project Structure

```
llm-jury/
├── src/
│   ├── __init__.py          # Package initialization
│   ├── config.py           # Configuration management
│   ├── providers.py        # LLM provider implementations
│   ├── evaluator.py        # Core evaluation logic
│   ├── dataset.py          # Dataset management
│   └── cli.py              # Command-line interface
├── main.py                 # Main entry point
├── requirements.txt        # Python dependencies
├── env.example            # Environment variables template
└── README.md              # This file
```

## Best Practices

### 1. API Key Management
- Never commit API keys to version control
- Use environment variables or secure key management
- Rotate keys regularly

### 2. Rate Limiting
- The framework includes built-in rate limiting
- Adjust `RATE_LIMIT_DELAY` for your API limits
- Monitor API usage and costs

### 3. Error Handling
- The framework includes comprehensive error handling
- Failed evaluations are logged and skipped
- Use `--verbose` flag for detailed debugging

### 4. Performance Optimization
- Use async processing for concurrent evaluations
- Limit dataset size for initial testing
- Monitor memory usage for large datasets

## Troubleshooting

### Common Issues

1. **API Key Errors**
   ```bash
   python main.py check-config
   ```

2. **Import Errors**
   ```bash
   pip install -r requirements.txt
   ```

3. **Rate Limiting**
   - Increase `RATE_LIMIT_DELAY` in your `.env` file
   - Reduce concurrent requests

4. **Memory Issues**
   - Use `--max-prompts` to limit dataset size
   - Process datasets in smaller batches

### Debug Mode

```bash
python main.py --verbose evaluate --sample-dataset creative_writing
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

This project is open source and available under the MIT License.

## Support

For issues and questions:
1. Check the troubleshooting section
2. Review the logs with `--verbose` flag
3. Create an issue with detailed error information

## Roadmap

- [ ] Support for additional LLM providers (Cohere, Hugging Face)
- [ ] Advanced evaluation metrics (BLEU, ROUGE, BERTScore)
- [ ] Web interface for results visualization
- [ ] Integration with evaluation frameworks (LangSmith, Weights & Biases)
- [ ] Automated benchmarking and regression testing
- [ ] Support for multimodal evaluation (images, audio)

---

**LLM Jury** - Making LLM evaluation accessible, comprehensive, and reliable. 🚀
