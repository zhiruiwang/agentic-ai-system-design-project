# Agentic AI System: AI Dungeon Master (Story-Driven Game Agent)


## Contents

- **`agentic_system.py`** — Main implementation (single-agent Dungeon Master using smolagents).
- **`agentic_system.ipynb`** — Jupyter notebook with task definition, architecture, example runs, and summary.
- **`Agentic_AI_System_Design_Report.pdf`** — System design and ethics report
- **`requirements.txt`** — Python dependencies. For full reproducibility run `pip freeze > requirements.txt` in your environment.

## Setup

```bash
pip install -r requirements.txt
```

Optional: set `OPENAI_API_KEY` to use OpenAI (via LiteLLM) for the agent model; otherwise the default is Hugging Face Inference.

## Run

- **Notebook:** Open `agentic_system.ipynb` and run all cells.
- **Script:** `python agentic_system.py`

## Framework

The agentic framework used is **smolagents** (ToolCallingAgent with custom tools: dice_roller, rule_validator, game_state).
