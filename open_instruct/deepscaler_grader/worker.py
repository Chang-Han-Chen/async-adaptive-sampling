"""Entry point run by a pinned, CPU-only Python interpreter."""

import json
import sys
from dataclasses import asdict
from importlib import import_module
from importlib.metadata import version
from multiprocessing.connection import Connection
from pathlib import Path


def serve(connection: Connection) -> None:
    try:
        for line in Path(__file__).with_name("requirements.txt").read_text().splitlines():
            if line and not line.startswith("#"):
                name, expected = line.split("==")
                actual = version(name)
                if actual != expected:
                    raise RuntimeError(f"{name}=={actual} installed, expected {expected}")
        # These imports must occur inside the startup handshake and in this interpreter.
        join_chord_boxes = import_module("as_vm.grading")._join_audited_chord_boxes
        grade_response_v2 = import_module("as_vm.vendor.grader_v2").grade_response_v2
    except Exception as exc:
        connection.send_bytes(json.dumps({"error": str(exc)}).encode())
        return
    connection.send_bytes(b"{}")
    while True:
        try:
            response, reference = json.loads(connection.recv_bytes())
        except EOFError:
            return
        result = grade_response_v2(join_chord_boxes(response, reference), reference)
        connection.send_bytes(json.dumps(asdict(result)).encode())


if __name__ == "__main__":
    with Connection(int(sys.argv[1])) as channel:
        serve(channel)
