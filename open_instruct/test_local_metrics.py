import json

import numpy as np

from open_instruct import local_metrics


def test_resume_archives_only_abandoned_steps(tmp_path):
    root = tmp_path / "metrics"
    local_metrics.restore(str(root), 0)
    for step in [9, 10, 11]:
        local_metrics.write(str(root), "train", step, {"compute/cost": np.int64(step * 100)})
    local_metrics.write(str(root), "eval", 11, {"pass_at_1": 0.75})
    (root / "job-notes.txt").write_text("keep")
    local_metrics.restore(str(root), 10)
    local_metrics.write(str(root), "train", 11, {"compute/cost": np.int64(1234), "hist": [1, 2]})
    [archive] = root.glob("superseded-*")
    assert sorted(p.name for p in archive.iterdir()) == ["eval-11.json", "train-11.json"]
    assert not (root / "eval-11.json").exists()
    assert (root / "job-notes.txt").read_text() == "keep"
    assert json.loads((root / "train-10.json").read_text())["compute/cost"] == 1000
    assert json.loads((root / "train-11.json").read_text()) == {"_step": 11, "compute/cost": 1234}
