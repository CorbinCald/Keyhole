# Keyhole

A multi-stage LLM query pipeline for generating high-quality answers using Google's Gemini API.

## Overview

Keyhole implements a query orchestration pipeline that:

1. **Improves** the user's initial query into multiple variations
2. **Generates** answers for each variation in parallel
3. **Evaluates** and scores each answer (0-10 scale)
4. **Selects** the best answer using ELO-style tournaments for tie-breaking
5. **Refines** (optional) through "overdrive" cycles that iteratively improve the best answer

## Features

- **Parallel Processing**: Generates and evaluates multiple answer variations concurrently
- **Intelligent Scoring**: Uses LLM-based evaluation with tie-breaker tournaments
- **Overdrive Mode**: Iteratively refine answers through critique cycles (0-3 levels)
- **Comparison Mode**: Save results from each overdrive level for analysis
- **Multiple Modes**:
  - **Standard Mode**: Evaluates answers against the original query
  - **Creative Mode**: Allows drift by evaluating against improved queries
  - **Code Mode**: Specialized prompts optimized for code generation

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/yourusername/Keyhole.git
   cd Keyhole
   ```

2. Create a virtual environment (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Set up your API key:
   ```bash
   cp .env.example .env
   # Edit .env and add your Gemini API key
   ```

## Usage

Run the interactive CLI:

```bash
python keyhole.py
```

You'll be prompted for:
- **Query**: Your question or task for the LLM
- **Overdrive Level**: 
  - `0` - No refinement (fastest)
  - `1-3` - Number of refinement cycles
  - `c` - Comparison mode (runs all levels and saves results)
- **Creative Mode** (`y/n`): Allow answers to drift from original intent
- **Code Mode** (`y/n`): Use code-optimized prompts

### Example

```
Please enter your query: Create a single-file HTML game with CSS and JavaScript
Enable Overdrive Mode? (0 for none, 1-3 for cycles, 'c' for comparison): 2
Enable Creative Mode? (y/n, default: n): n
Enable Code Mode? (y/n, default: n): y
```

## Configuration

Key settings in `keyhole.py`:

```python
CONFIG = {
    "NUM_PARALLEL_CALLS": 7,     # Parallel variations per stage
    "DEBUG": True,               # Verbose output
    "TIMEOUTS": {
        "DEFAULT": 300,          # API timeout in seconds
        "PRO_MODEL": 300,
    },
    "RETRY": {
        "MAX_ATTEMPTS": 3,       # Retry attempts for failed calls
        "BASE_DELAY": 2,         # Initial retry delay
    }
}
```

## Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| `GEMINI_API_KEY` | Yes | Your Google Gemini API key |
| `KEYHOLE_DEBUG` | No | Override debug mode (`1`/`true`/`yes` to enable) |

## Project Structure

```
Keyhole/
├── keyhole.py      # Main pipeline implementation
├── prompts.py      # Centralized prompt templates
├── requirements.txt
├── .env.example
└── README.md
```

## How It Works

### Pipeline Stages

1. **Query Improvement**: Rewrites the user's query into multiple variations, each potentially emphasizing different aspects

2. **Answer Generation**: Generates answers for each query variation in parallel

3. **Evaluation**: Scores each answer on a 0-10 scale based on how well it addresses the query

4. **Tie-Breaking**: When multiple answers share the top score, runs a round-robin tournament with head-to-head comparisons

5. **Overdrive** (optional): Takes the best answer and generates improved versions through critique, then re-evaluates to find the new best

### Comparison Mode

When using comparison mode (`c`), the pipeline:
- Runs all 3 overdrive levels
- Saves results incrementally to prevent data loss
- Creates a dedicated output folder with:
  - Individual result files for each level
  - Metadata files with scores and settings
  - A summary comparing all results