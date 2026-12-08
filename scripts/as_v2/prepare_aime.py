"""Prepare the 30 AIME 2025 questions for the in-loop math verifier."""

import argparse
from pathlib import Path

from datasets import Dataset, load_dataset
from datasets.exceptions import DatasetNotFoundError

ORIGINAL = "allenai/aime_2025_openinstruct"
PUBLIC = "MathArena/aime_2025"
PUBLIC_REVISION = "c94da77eb22bbd6439e62a323bec18493a421302"


def prepare() -> tuple[Dataset, str]:
    try:
        raw = load_dataset(ORIGINAL, split="train")
        pairs = [(row["messages"], row["ground_truth"]) for row in raw]
        source = ORIGINAL
    except DatasetNotFoundError:
        raw = load_dataset(PUBLIC, split="train", revision=PUBLIC_REVISION)
        pairs = [([{"role": "user", "content": row["problem"]}], row["answer"]) for row in raw]
        source = f"{PUBLIC}@{PUBLIC_REVISION}"

    prompts = set()
    rows = []
    for messages, answer in pairs:
        prompt = tuple(m["content"].strip() for m in messages if m["role"] == "user")
        label = str(answer).strip()
        if not prompt or not all(prompt) or not label.isdecimal() or not 0 <= int(label) <= 999:
            raise ValueError(f"{source}: invalid AIME prompt or numeric answer")
        prompts.add(prompt)
        rows.append({"messages": messages, "ground_truth": label, "dataset": "math_aime_2025"})
    if len(rows) != 30 or len(prompts) != 30:
        raise ValueError(f"{source}: expected 30 distinct AIME questions")
    return Dataset.from_list(rows), source


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    output = parser.parse_args().output
    dataset, source = prepare()
    output.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_parquet(str(output))
    print(f"Prepared {len(dataset)} questions from {source} at {output}")
