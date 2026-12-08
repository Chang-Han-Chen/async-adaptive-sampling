"""Step-indexed scalar metrics for the GRPO driver."""

import json
import math
import os
import re
import tempfile
from numbers import Integral, Real
from pathlib import Path
from typing import Literal


def restore(directory: str | None, completed_step: int) -> None:
    """Retain the history up to the restored checkpoint and archive any abandoned continuation."""
    if directory is None:
        return
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    archive = None
    for path in root.iterdir():
        match = re.fullmatch(r"(?:train|eval)-(\d+)\.json", path.name)
        if match and int(match[1]) > completed_step:
            if archive is None:
                archive = Path(tempfile.mkdtemp(prefix="superseded-", dir=root))
            path.rename(archive / path.name)


def write(directory: str | None, kind: Literal["train", "eval"], step: int, metrics: dict) -> None:
    if directory is None:
        return
    row = {}
    for name, value in metrics.items():
        if isinstance(value, Integral):
            row[name] = int(value)
        elif isinstance(value, Real):
            row[name] = float(value) if math.isfinite(value) else None
    row["_step"] = step
    path = Path(directory) / f"{kind}-{step}.json"
    temporary = path.with_suffix(".tmp")
    with temporary.open("w") as stream:
        json.dump(row, stream, allow_nan=False)
        stream.write("\n")
    os.replace(temporary, path)
