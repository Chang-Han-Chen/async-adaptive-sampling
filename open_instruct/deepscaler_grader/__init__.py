"""DeepScaleR final-answer grading from the December 2 AS-VM release.

The reward actor and prior estimator share a serial CPU worker per process.
DEEPSCALER_GRADER_PYTHON selects a Python environment with the adjacent pinned
requirements. GPU dependencies and the legacy verifier stay in their own environment.
"""

from __future__ import annotations

import atexit
import json
import os
import subprocess
import threading
from dataclasses import dataclass
from multiprocessing import Pipe
from multiprocessing.connection import Connection
from pathlib import Path

GRADER_VERSION = "as_vm_v2.11-deepscaler-20261202-r1"
_PACKAGE = Path(__file__).resolve().parent


def is_deepscaler_dataset(name: str) -> bool:
    name = name.lower()
    return name in {"math_deepscaler", "math_deepscaler_heldout_hard"}


@dataclass(frozen=True)
class Grade:
    status: str
    reason: str
    answer: str | None = None

    @property
    def reward(self) -> int | None:
        if self.status == "correct":
            return 1
        if self.status in ("wrong", "missing_final"):
            return 0
        return None

    def verified_score(self, label: str | dict) -> int | None:
        if self.status == "invalid_reference":
            raise ValueError(f"Invalid DeepScaleR grading reference {label!r}: {self.reason}")
        if self.status not in {"correct", "wrong", "missing_final", "unresolved"}:
            raise RuntimeError(f"Unexpected DeepScaleR grade {self.status}: {self.reason}")
        return self.reward


class _Worker:
    def __init__(self) -> None:
        self.process: subprocess.Popen | None = None
        self.channel: Connection | None = None
        self.lock = threading.Lock()

    def close(self) -> None:
        if self.channel is not None:
            self.channel.close()
            self.channel = None
        if self.process is not None:
            if self.process.poll() is None:
                self.process.kill()
            self.process.wait(timeout=5)
            self.process = None

    def start(self) -> None:
        python = os.environ.get("DEEPSCALER_GRADER_PYTHON", str(_PACKAGE.parents[1] / ".venv-deepscaler/bin/python"))
        self.channel, child = Pipe()
        try:
            with child:
                self.process = subprocess.Popen(
                    [python, "-E", "-s", str(_PACKAGE / "worker.py"), str(child.fileno())], pass_fds=(child.fileno(),)
                )
            if not self.channel.poll(30):
                raise TimeoutError("no startup acknowledgement within 30 seconds")
            ready = json.loads(self.channel.recv_bytes())
            if "error" in ready:
                raise RuntimeError(ready["error"])
        except (OSError, RuntimeError, EOFError) as exc:
            self.close()
            raise RuntimeError(
                f"DeepScaleR grader startup failed with {python!r}: {exc}. "
                f"Install {_PACKAGE / 'requirements.txt'} and set DEEPSCALER_GRADER_PYTHON."
            ) from exc

    def grade(self, response: str, reference: str | dict) -> Grade:
        payload = json.dumps([response, reference], allow_nan=False).encode()
        # The process and both requests in a retry must be owned by one caller.
        with self.lock:
            for _attempt in range(2):
                if self.channel is None:
                    self.start()
                assert self.channel is not None
                try:
                    self.channel.send_bytes(payload)
                    if not self.channel.poll(1.0):
                        raise TimeoutError("worker_timeout")
                    result = Grade(**json.loads(self.channel.recv_bytes()))
                    if result.reason == "grader_timeout":
                        raise TimeoutError(result.reason)
                    return result
                except TimeoutError as exc:
                    failure = exc
                    self.close()
                    if _attempt == 1:
                        return Grade("unresolved", str(exc))
                except (OSError, EOFError, ValueError, TypeError) as exc:
                    failure = exc
                    self.close()
            raise RuntimeError(f"DeepScaleR grading failed twice on the same response: {failure}") from failure


_worker = _Worker()
atexit.register(_worker.close)


def _after_fork() -> None:
    # The parent owns the inherited PID. Closing only the child's duplicate fd
    # prevents shutdown in one process from terminating another process's worker.
    global _worker
    if _worker.channel is not None:
        _worker.channel.close()
    atexit.unregister(_worker.close)
    _worker = _Worker()
    atexit.register(_worker.close)


os.register_at_fork(after_in_child=_after_fork)


def grade_response(response: str, label: str | dict) -> Grade:
    """Grade one completion. A solver deadline returns unresolved after a retry; infrastructure failures raise."""
    if isinstance(label, str) and label.lstrip().startswith("{") and label.lstrip()[1:].lstrip().startswith('"'):
        # Arrow columns can encode a structured reference alongside scalar golds.
        label = json.loads(label)
    if not isinstance(response, str) or not isinstance(label, (str, dict)):
        raise TypeError("DeepScaleR requires response text and a string or structured answer reference")
    return _worker.grade(response, label)


def verified_score(response: str, label: str | dict) -> int | None:
    """Return the binary reward or None for an unresolved answer. Invalid golds are fatal."""
    return grade_response(response, label).verified_score(label)
