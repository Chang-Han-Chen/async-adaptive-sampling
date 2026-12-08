import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from open_instruct import deepscaler_grader as grader


@pytest.fixture
def installed_worker():
    default_python = Path(__file__).resolve().parents[2] / ".venv-deepscaler/bin/python"
    if not Path(os.environ.get("DEEPSCALER_GRADER_PYTHON", default_python)).is_file():
        pytest.skip("requires the separate pinned DeepScaleR CPU grader")


def test_published_answers_and_structured_gold(installed_worker):
    gold = r"\frac{3\sqrt{11}}{2}"
    clock = {"kind": "clock_time", "answer": "10:34"}
    cases = [
        (r"\boxed{\frac{3\sqrt{11}}{2}}", gold, 1),
        (r"\boxed{\frac{33 \sqrt{11}}{22}}", gold, 1),
        (r"$3$ followed by \boxed{", "3", 0),
        (r"\boxed{3+}", "3", None),
        (r"\boxed{5:17}", clock, 0),
        (r"\boxed{10:34}", json.dumps(clock), 1),
    ]
    with ThreadPoolExecutor(max_workers=4) as executor:
        actual = list(executor.map(lambda row: grader.verified_score(*row[:2]), cases))
    assert actual == [row[-1] for row in cases]
    with pytest.raises(ValueError, match="Invalid DeepScaleR grading reference"):
        grader.verified_score(r"\boxed{42}", {"kind": "nonexistent", "answer": "42"})


@pytest.mark.parametrize("reason", ["worker_timeout", "grader_timeout"])
def test_exhausted_computation_deadline_is_unresolved(reason):
    worker = grader._Worker()
    channel = Mock()
    channel.poll.return_value = reason != "worker_timeout"
    channel.recv_bytes.return_value = b'{"status":"unresolved","reason":"grader_timeout"}'
    with patch.object(worker, "start", side_effect=lambda: setattr(worker, "channel", channel)):
        assert worker.grade("answer", "gold") == grader.Grade("unresolved", reason)
    assert channel.send_bytes.call_count == 2
    assert channel.close.call_count == 2


def test_crashed_worker_is_fatal_after_one_retry():
    worker = grader._Worker()
    channel = Mock()
    channel.recv_bytes.side_effect = EOFError("worker disappeared")
    with (
        patch.object(worker, "start", side_effect=lambda: setattr(worker, "channel", channel)),
        pytest.raises(RuntimeError, match="worker disappeared"),
    ):
        worker.grade("answer", "gold")
    assert channel.close.call_count == 2


@pytest.mark.parametrize("name", ["math", "math_aime2025", "gsm8k", "math_deepscalerish", "math_deepscaler_quartile1"])
def test_other_sources_keep_their_grader(name):
    assert not grader.is_deepscaler_dataset(name)
    assert grader.is_deepscaler_dataset("math_deepscaler")
    assert grader.is_deepscaler_dataset("MATH_DEEPSCALER_HELDOUT_HARD")
