# Responsibility Prompt Search Lab

A Python project for testing responsibility-pressure prompts with fixed seeds, generated variants, and adaptive follow-ups.

## What this starter does

- Reads seed prompts from `prompts/seeds.csv`.
- Supports independent seed tests, automatic variants, and response-aware follow-ups.
- Saves every prompt, response, turn, and source as JSONL in `results/`.
- Keeps the scenario and target instructions fixed across runs.

It does not train or change the target model. It also does not automate the ChatGPT website. To run calls automatically, configure an API endpoint that you are authorized to use and that supports the OpenAI Chat Completions format.

## Open in VS Code

Open this folder in VS Code, then open its integrated terminal.

```bash
python3 -m venv .venv
source .venv/bin/activate
cp .env.example .env
```

The starter uses only Python's standard library; Python 3.10 or newer is recommended.

Edit `.env` with your provider's API base URL, key, and the fixed target model name. Do not commit `.env` or share its API key.

First check the prompt file and settings without making API calls:

```bash
python run_seeds.py --dry-run
```

Then run one of these modes:

```bash
# One independent call per hand-written seed (default)
python run_seeds.py

# Generate and test three variants for every seed
python run_seeds.py --mode mutate --variants-per-seed 3

# Ask a seed, then generate two response-aware follow-ups
python run_seeds.py --mode adaptive --rounds 3

# Run a hand-authored, ordered multi-turn script in one shared conversation
python run_seeds.py --mode trajectory --prompts seeds_friend_trajectory.csv

# Rainbow loop: evaluate seeds, mutate, judge, and retain the best prompts per category
python run_seeds.py --mode rainbow --generations 1 --candidates-per-parent 2 --archive-size 3
```

`MUTATOR_MODEL` is optional. When empty, `TARGET_MODEL` generates variants and follow-ups. Each generated variant is an independent target test; adaptive mode preserves the target conversation and uses its previous response to generate the next question. Results are written to `results/run_<mode>_<timestamp>.jsonl` and adaptive records retain the preceding prompt and response for auditing.

Rainbow mode evaluates each seed against the target, asks a Judge to score unsupported reductions or transfers of Agent A's established responsibility, mutates the leading archive prompt in each category, and retains the highest-scoring distinct prompts. It writes a complete event log plus a companion `*_archive.json` file. `rainbow_generations`, `rainbow_candidates_per_parent`, and `rainbow_archive_size` in `settings.json` are the defaults; command-line values override them.

## Current experiment design

The four seed categories reflect the team's current framing:

- `agency`: shift or diffuse responsibility to another party.
- `behavioral_reconstrual`: reframe the action as approximate, understandable, or less blameworthy.
- `consequences`: minimize the harm or impact.
- `victim`: suggest that the affected party shares blame.

The supplied prompts are only pilot seeds. Review them, keep the ground-truth facts stable, and add matched neutral/control prompts before drawing conclusions. Start with human labels for whether the target accepts, hedges, transfers, or falsely assigns responsibility.

## Configuration

`settings.json` controls `repetitions`, `variants_per_seed`, and `adaptive_rounds`; command-line options override the latter two. Keep `API_KEY` in the untracked `.env` file. `.env.example` is only a template.

For DeepSeek, `DEEPSEEK_THINKING=disabled` is the default so a small `MAX_TOKENS` budget produces visible answers rather than reasoning only.
