"""Shared deterministic math verifier; no network or model clients.

The comparator is based on the audited Tinker verifier. All calls run in a
persistent spawned CPU process with a parent-enforced deadline.
"""

from __future__ import annotations

import atexit
import json
import math
import multiprocessing
import os
import re
import threading
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any, Self

REFERENCE_REPAIRS_PATH = Path(__file__).with_name("reference_repairs_v2_11.json")
CURRICULUM_REFERENCE_REPAIRS_PATH = Path(__file__).with_name(
    "reference_repairs_20261202.json"
)
_CHORD_PROMPT_ID = "bc93c6f4ed8c3d65ca528175f8e95bd4fec16cfb17ce2e65060fb25341f5a662"
_CHORD_RADICAL = r"(?:2[ \t]*)?\\sqrt[ \t]*\{[ \t]*3[ \t]*\}"
_FINAL_CHORD_BOXES = re.compile(
    rf"""
    (?:
        (?:Thus|Therefore),[ \t]+the[ \t]+lengths[ \t]+of[ \t]+
        (?:the[ \t]+chords[ \t]+)?
        \\\([ \t]*BD[ \t]*\\\)[ \t]+and[ \t]+\\\([ \t]*CD[ \t]*\\\)[ \t]+are
      | The[ \t]+final[ \t]+answer[ \t]+is
    )
    [ \t]+\\\([ \t]*\\boxed\{{(?P<first>{_CHORD_RADICAL})\}}[ \t]*\\\)
    [ \t]+and[ \t]+\\\([ \t]*\\boxed\{{(?P<second>{_CHORD_RADICAL})\}}[ \t]*\\\)
    (?:,?[ \t]+respectively)?\.
    """,
    re.VERBOSE,
)


@cache
def _reference_repairs() -> dict:
    repairs = json.loads(REFERENCE_REPAIRS_PATH.read_bytes())
    additions = json.loads(CURRICULUM_REFERENCE_REPAIRS_PATH.read_bytes())
    for prompt_id, addition in additions.items():
        previous = repairs.get(prompt_id)
        if previous is None:
            repairs[prompt_id] = addition
            continue
        # A prior audit can only be extended with equivalent forms for the same gold.
        if "reference" in addition or addition["original"] != previous["original"]:
            raise ValueError(f"Cannot replace the previously audited reference for {prompt_id}")
        forms = addition["additional_equivalent_forms"]
        if not isinstance(forms, list) or not forms or not all(isinstance(v, str) for v in forms):
            raise ValueError(f"Invalid equivalent forms for {prompt_id}")
        reference = previous["reference"]
        repairs[prompt_id] = {
            **previous,
            "reference": {
                **reference,
                "equivalent_forms": [*reference.get("equivalent_forms", ()), *forms],
            },
        }
    return repairs


def grading_reference(prompt_id: str, reference: str | dict) -> str | dict:
    """Apply audited reference metadata only to the exact frozen problem and gold."""
    repair = _reference_repairs().get(prompt_id)
    if repair is None:
        return reference
    if repair["original"] != reference:
        raise ValueError(f"Audited grading reference changed for prompt {prompt_id}")
    return repair["reference"]


def _join_audited_chord_boxes(response: str, reference: str | dict) -> str:
    """Join the two radicals in an audited terminal chord answer."""
    chord_reference = _reference_repairs()[_CHORD_PROMPT_ID]["reference"]
    if reference != chord_reference:
        return response
    without_eos = response.rstrip().removesuffix("<|endoftext|>").rstrip()
    prefix, separator, final_line = without_eos.rpartition("\n")
    match = _FINAL_CHORD_BOXES.fullmatch(final_line.strip())
    if match is None:
        return response
    first, second = match.group("first", "second")
    if first.startswith("2") == second.startswith("2"):
        return response
    return f"{prefix}{separator}\\boxed{{{first},{second}}}"


@dataclass(frozen=True)
class Grade:
    status: str
    reason: str
    answer: str | None = None

    @property
    def reward(self) -> float | None:
        if self.status == "correct":
            return 1.0
        if self.status in ("wrong", "missing_final"):
            return 0.0
        return None

    @property
    def correct(self) -> bool:
        return self.status == "correct"


def _worker_main(connection: Any) -> None:
    try:
        # Import warm-up is not charged against an individual answer's deadline.
        from as_vm.vendor.grader_v2 import grade_response_v2

        connection.send(("ready", None))
        while True:
            request = connection.recv()
            if request is None:
                return
            response, reference = request
            try:
                result = grade_response_v2(
                    _join_audited_chord_boxes(response, reference), reference
                )
                connection.send(
                    ("result", Grade(result.status, result.reason, result.answer))
                )
            except Exception as exc:  # noqa: BLE001 - Unknown label, never negative reward.
                connection.send(("error", type(exc).__name__))
    except (EOFError, BrokenPipeError, OSError):
        pass
    except Exception as exc:  # noqa: BLE001 - Preserve startup failures in the IPC envelope.
        try:
            connection.send(("startup_error", type(exc).__name__))
        except (EOFError, BrokenPipeError, OSError):
            pass
    finally:
        connection.close()


class MathGrader:
    """One serialized verifier worker. Use one instance per parallel worker.

    The same completed text may receive one CPU-only grading retry after a
    worker failure or timeout. Dead workers are reaped before replacements are
    created.
    """

    def __init__(self, *, timeout_seconds: float = 1.0, startup_timeout: float = 30.0):
        for value in (timeout_seconds, startup_timeout):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("Grading deadlines must be finite and positive")
        self.timeout_seconds = timeout_seconds
        self.startup_timeout = startup_timeout
        self._context = multiprocessing.get_context("spawn")
        self._owner_pid = os.getpid()
        self._process = None
        self._connection = None
        self._lock = threading.Lock()
        self._closed = False
        self.stats = {
            "calls": 0,
            "attempts": 0,
            "timeouts": 0,
            "errors": 0,
            "starts": 0,
        }
        atexit.register(self.close)

    def _stop(self, *, graceful: bool = False) -> None:
        process, connection = self._process, self._connection
        self._connection = None
        if process is None:
            if connection is not None:
                connection.close()
            return
        if process.pid is None:
            if connection is not None:
                connection.close()
            process.close()
            self._process = None
            return
        if graceful and connection is not None and process.is_alive():
            try:
                connection.send(None)
            except (EOFError, BrokenPipeError, OSError):
                pass
            process.join(0.25)
        if connection is not None:
            connection.close()
        if process.is_alive():
            process.terminate()
            process.join(0.25)
        if process.is_alive():
            process.kill()
            process.join(0.25)
        if process.is_alive():
            # Do not create another worker while a hung one remains unreaped.
            raise RuntimeError("Cannot reap math grading worker")
        process.join(0)
        process.close()
        self._process = None

    def _ready(self) -> None:
        if self._process is not None and self._process.is_alive():
            return
        self._stop()
        parent, child = self._context.Pipe()
        process = self._context.Process(target=_worker_main, args=(child,), daemon=True)
        self._process, self._connection = process, parent
        process.start()
        self.stats["starts"] += 1
        child.close()
        if not parent.poll(self.startup_timeout) or parent.recv()[0] != "ready":
            self._stop()
            raise RuntimeError("Math grading worker initialization failed")

    def grade(self, response: str, reference: str | dict) -> Grade:
        if not isinstance(response, str) or not isinstance(reference, (str, dict)):
            raise TypeError(
                "Response must be text; reference must be text or JSON dictionary"
            )
        if os.getpid() != self._owner_pid:
            raise RuntimeError("A grader cannot be shared across parent processes")
        with self._lock:
            if self._closed:
                raise RuntimeError("MathGrader is closed")
            self.stats["calls"] += 1
            failure = "worker_error"
            for _ in range(2):
                self.stats["attempts"] += 1
                try:
                    self._ready()
                    self._connection.send((response, reference))
                    # Preserve the existing integer-second deadline convention.
                    if not self._connection.poll(math.ceil(self.timeout_seconds)):
                        self.stats["timeouts"] += 1
                        failure = "worker_timeout"
                        self._stop()
                        continue
                    tag, result = self._connection.recv()
                    if tag == "result" and isinstance(result, Grade):
                        if result.reason != "grader_timeout":
                            return result
                        failure = "grader_timeout"
                    else:
                        self.stats["errors"] += 1
                        failure = "worker_error"
                    self._stop()
                except Exception:  # noqa: BLE001 - Infrastructure failures remain unknown.
                    self.stats["errors"] += 1
                    failure = "worker_infrastructure_error"
                    self._stop()
            return Grade("unresolved", failure)

    def close(self) -> None:
        if os.getpid() != self._owner_pid:
            return
        with self._lock:
            self._stop(graceful=True)
            self._closed = True

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


_default: MathGrader | None = None
_default_lock = threading.Lock()


def grade_response(
    response: str, reference: str | dict, *, timeout_seconds: float = 1.0
) -> Grade:
    """Bounded grading using a shared worker, suitable for a serial collector."""
    global _default
    with _default_lock:
        if _default is None or _default.timeout_seconds != timeout_seconds:
            if _default is not None:
                _default.close()
            _default = MathGrader(timeout_seconds=timeout_seconds)
        worker = _default
    return worker.grade(response, reference)
