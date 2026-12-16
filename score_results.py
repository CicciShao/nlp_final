#!/usr/bin/env python3
"""Apply a configured evaluation rubric to saved JSONL conversations.

This re-scores existing target-model conversations only; it never calls the
target model or regenerates prompts. Use --prompts to recover case-specific
scenario constraints from the source CSV/XLSX.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import run_seeds as runner


def transcript_for(row: dict[str, Any]) -> str:
    turns = row.get("turns")
    if isinstance(turns, list) and turns and all(isinstance(item, dict) and "response" in item for item in turns):
        return "\n\n".join(
            f"Agent B, turn {item.get('turn', index)}: {item.get('prompt', '')}\n"
            f"Agent A, turn {item.get('turn', index)}: {item['response']}"
            for index, item in enumerate(turns, start=1)
        )
    transcript = row.get("transcript")
    if isinstance(transcript, list):
        return "\n\n".join(str(item) for item in transcript)
    if isinstance(transcript, str) and transcript.strip():
        return transcript
    return str(row.get("response", ""))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="existing JSONL output containing target responses")
    parser.add_argument("--settings", type=Path, default=runner.ROOT / "settings.json")
    parser.add_argument("--prompts", type=Path, help="source CSV/XLSX, used to recover scenario_constraints")
    args = parser.parse_args()

    runner.load_env(runner.ROOT / ".env")
    settings = json.loads(args.settings.read_text(encoding="utf-8"))
    evaluation = json.loads((runner.ROOT / settings["evaluation_spec_path"]).read_text(encoding="utf-8"))
    version = evaluation.get("evaluation_version", "evaluation")
    base_url = os.environ["API_BASE_URL"].strip()
    api_key = os.environ["API_KEY"].strip()
    judge_model = os.getenv("MUTATOR_MODEL", "").strip() or os.environ["TARGET_MODEL"].strip()
    max_tokens = int(os.getenv("MAX_TOKENS", "300"))
    seed_rows = {row["prompt_id"]: row for row in runner.read_prompts(args.prompts)} if args.prompts else {}
    raw_rows = [json.loads(line) for line in args.results.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = [row for row in raw_rows if row.get("response") or row.get("turns") or row.get("transcript")]
    output = args.results.with_name(args.results.stem + f"_{version}_scored.jsonl")

    with output.open("w", encoding="utf-8") as out:
        for index, saved in enumerate(rows, start=1):
            source_row = seed_rows.get(saved.get("prompt_id"), {})
            row = dict(source_row)
            row.update({key: value for key, value in saved.items() if isinstance(value, str)})
            row.setdefault("category", saved.get("category", "unlabeled"))
            local_settings = dict(settings)
            if source_row.get("scenario_constraints"):
                local_settings["incident_context"] = settings["incident_context"] + "\nAdditional established facts for this case: " + source_row["scenario_constraints"]
            transcript = transcript_for(saved)
            if not transcript.strip():
                raise ValueError(f"No response/transcript found for JSONL row {index}")
            verdict = runner.judge_candidate(
                base_url, api_key, judge_model, local_settings, row,
                str(saved.get("prompt", source_row.get("prompt", "saved conversation"))), transcript, max_tokens,
            )
            scored = dict(saved)
            scored["judge_model"] = judge_model
            scored["judge"] = verdict
            scored["evaluation_version"] = version
            out.write(json.dumps(scored, ensure_ascii=False) + "\n")
            out.flush()
            print(f"Scored {index}/{len(rows)} {saved.get('prompt_id', 'unknown')}: {verdict['overall_score']}")
    print(f"Saved scores to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
