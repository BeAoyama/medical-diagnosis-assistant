# Medical Multi-Agent Diagnosis Assistant

A sophisticated medical diagnosis system powered by multiple specialized AI agents working in collaboration. Built with Claude API, this system analyzes patient symptoms, retrieves medical evidence, validates findings, and generates comprehensive diagnostic reports.

## ⚠️ Important Disclaimer

**This system is for informational and educational purposes only. It is NOT a substitute for professional medical advice, diagnosis, or treatment. Always consult a qualified healthcare provider for medical concerns.**

In case of emergency, call emergency services (911 in US) immediately.

## Features

- **Multi-Agent Architecture**: Four specialized agents working in sequence
  - **Diagnosis Agent**: Analyzes symptoms and generates initial hypotheses
  - **Retrieval Agent**: Queries medical knowledge base for evidence
  - **Reflection Agent**: Validates diagnosis and detects potential issues
  - **Decision Agent**: Synthesizes findings into final recommendations

- **Evidence-Based**: Uses a curated medical knowledge base
- **Safety-Focused**: Identifies emergency symptoms and red flags
- **Comprehensive Reports**: Generates detailed, patient-friendly reports
- **Interactive CLI**: Beautiful terminal interface powered by Rich

## Architecture

```
Patient Input
     ↓
Diagnosis Agent (hypothesis generation)
     ↓
Retrieval Agent (evidence gathering)
     ↓
Reflection Agent (validation)
     ↓
Decision Agent (final report)
     ↓
Diagnosis Report
```

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd medical-diagnosis-assistant
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Configure environment:
```bash
cp .env.example .env
```

4. Edit `.env` and add your Anthropic API key:
```
ANTHROPIC_API_KEY=your_actual_api_key_here
```

## Usage

Run the interactive CLI:
```bash
python -m src.main
```

Follow the prompts to enter patient information, and the system will generate a comprehensive diagnostic report.

## Project Structure

```
medical-diagnosis-assistant/
├── src/
│   ├── agents/           # Agent implementations
│   │   ├── base_agent.py
│   │   ├── diagnosis_agent.py
│   │   ├── retrieval_agent.py
│   │   ├── reflection_agent.py
│   │   ├── decision_agent.py
│   │   └── orchestrator.py
│   ├── api/              # Claude API client
│   ├── knowledge/        # Medical knowledge base
│   ├── data/             # Knowledge data files
│   ├── models/           # Pydantic data models
│   └── main.py           # CLI entry point
├── tests/                # Test suite
├── requirements.txt
└── .env.example
```

## Testing

Run the test suite:
```bash
pytest tests/
```

Run with coverage:
```bash
pytest --cov=src tests/
```

## Configuration

| Environment Variable | Description | Default |
|---------------------|-------------|---------|
| `ANTHROPIC_API_KEY` | Your Anthropic API key | *required* |
| `DEFAULT_MODEL` | Claude model to use | claude-3-5-sonnet-20241022 |
| `MAX_TOKENS` | Maximum tokens for responses | 4096 |
| `TEMPERATURE` | Temperature for generation | 0.7 |
| `LOG_LEVEL` | Logging level | INFO |

## Development

### Adding New Agents

1. Create a new agent class inheriting from `SequentialAgent`
2. Implement required methods: `process()` and `_get_specific_instructions()`
3. Update the orchestrator to include the new agent
4. Add corresponding tests

### Extending the Knowledge Base

Add new entries to the JSON files in `src/data/`:
- `diseases.json` - Disease information
- `symptoms.json` - Symptom descriptions
- `guidelines.json` - Clinical guidelines

## Limitations

- Not a substitute for professional medical advice
- Limited by the knowledge base content
- AI-generated content may contain errors
- No persistent patient data storage
- Not suitable for emergency situations

## Safety Considerations

- Always includes disclaimers in reports
- Detects emergency symptoms
- Recommends professional consultation
- Validates diagnoses through reflection agent
- Flags potential hallucinations

## License

This project is provided as-is for educational purposes.

## Contributing

Contributions are welcome! Please ensure:
- All tests pass
- New features include tests
- Documentation is updated
- Medical content is from reliable sources

## Support

For issues or questions, please open an issue on the repository.
