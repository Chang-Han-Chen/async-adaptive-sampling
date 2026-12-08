import json
import shutil
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from safetensors.numpy import save_file

from open_instruct import local_metrics
from open_instruct import offline_eval_snapshots as snapshots

REV = "a" * 40
RUN = "ds_asv2_t1_s1_audit1"
POLICY = {
    "global_tag": "global_step49",
    "model_name_or_path": "Qwen/Qwen3-4B-Base",
    "model_revision": REV,
    "weight_bytes": 16,
}
METER = {"inference_response_tokens": 123456789, "trained_response_tokens": 12008736, "trained_rollouts": 512}
COST = METER["inference_response_tokens"] + 3 * METER["trained_response_tokens"]


@pytest.fixture
def policy(tmp_path, monkeypatch):
    monkeypatch.setenv("AS_OFFLINE_EVAL_ARCHIVE_HOST", "archive-node.example")
    opts = SimpleNamespace(
        trainer_backend="deepspeed",
        local_eval_every=-1,
        eval_on_step_0=False,
        save_freq=-1,
        checkpoint_state_freq=25,
        num_training_steps=400,
        checkpoint_state_dir=str(tmp_path / "native"),
        local_metrics_dir=str(tmp_path / "metrics"),
        offline_eval_snapshot_interval=50,
        offline_eval_metadata_dir=str(tmp_path / "meta"),
        run_name=RUN,
        offline_eval_snapshot_dir=str(tmp_path / "stage"),
        offline_eval_spill_dir=None,
        output_dir=str(tmp_path / "final" / RUN),
        world_size=2,
    )
    Path(opts.local_metrics_dir).mkdir()
    Path(opts.output_dir).parent.mkdir()
    publisher = snapshots.SnapshotPublisher(opts, None)
    monkeypatch.setattr(
        snapshots.os, "statvfs", lambda root: SimpleNamespace(f_bavail=250, f_blocks=500, f_frsize=2**30)
    )
    return publisher


def native(step=50):
    return {
        "training_step": step,
        "train_episode": 18,
        "generation_episode": 86,
        "data_prep_actor_state": {"last_consumed_step": step - 1, "training_step": step, "compute_meter": dict(METER)},
    }


def boundary(p, step=50, skipped=True):
    if not skipped:
        local_metrics.write(
            str(p.metrics),
            "train",
            step,
            {
                "training_step": step,
                **{f"compute/{k}": float(np.float32(v)) for k, v in {**METER, "cost": COST}.items()},
            },
        )
    return p.boundary(
        native(step), "global_step49" if skipped else "global_step48", [POLICY, POLICY], empty_batch=skipped
    )


def write(path):
    path = Path(path)
    if (path / ".checkpoint_complete").exists():
        return
    for name in ("config.json", "tokenizer_config.json", "tokenizer.json"):
        (path / name).write_text("{}")
    save_file({"model.weight": np.arange(4, dtype=np.float32)}, str(path / "model.safetensors"))
    (path / ".checkpoint_complete").touch()


def acknowledge(p, rec, folder):
    manifest = (folder / snapshots.MANIFEST).read_bytes()
    receipt = {
        k: rec[k]
        for k in (
            "run_name",
            "source_id",
            "snapshot_id",
            "training_step",
            "optimization_steps_done",
            "global_tag",
            "compute_cost",
            "train_metrics_sha256",
            "source_revision",
            "final",
        )
    }
    receipt.update(
        schema=1,
        archive_host="archive-node.example",
        sha256={f.name: snapshots.sha(f.read_bytes()) for f in folder.iterdir()},
        file_sizes={f.name: f.stat().st_size for f in folder.iterdir()},
    )
    receipt["receipt_sha256"] = snapshots.sha(snapshots.encoded(receipt))
    snapshots.durable_record(p.shared(rec, archive=True), snapshots.encoded(receipt))
    assert receipt["sha256"][snapshots.MANIFEST] == snapshots.sha(manifest)


@pytest.mark.parametrize("skipped", [True, False])
def test_boundary_captures_true_cost_uuid_and_optimizer(policy, skipped):
    record = boundary(policy, skipped=skipped)
    assert record["arm"] == "asv2_t1"
    assert record["compute_cost"] == COST and record["compute_meter"] == {**METER, "cost": COST}
    assert (
        record["global_tag"] == "global_step49" and record["optimizer_step"] == record["optimization_steps_done"] == 49
    )
    assert record["skipped_update"] == skipped and record["final"] is False
    assert record["train_metrics_sha256"] == snapshots.sha((policy.metrics / "train-50.json").read_bytes())
    if skipped:
        assert json.loads((policy.metrics / "train-50.json").read_bytes())["skipped_update"] == 1


def test_reject_disagreement_wrong_cost_and_missing_step(policy):
    state = native()
    with pytest.raises(ValueError, match="disagree"):
        policy.boundary(state, "global_step48", [POLICY, POLICY | {"global_tag": "global_step48"}], False)
    with pytest.raises(FileNotFoundError):
        policy.boundary(state, "global_step48", [POLICY], False)
    local_metrics.write(
        str(policy.metrics), "train", 50, {f"compute/{k}": v for k, v in (METER | {"cost": 0}).items()}
    )
    with pytest.raises(ValueError, match="costs differ"):
        policy.boundary(state, "global_step48", [POLICY], False)


def test_publish_retry_catalog_and_archive_reclaim(policy):
    rec = boundary(policy)
    writer = Mock(side_effect=write)
    policy.publish(rec, writer, "global_step49")
    src = policy.stage / RUN / "step_50"
    data = (src / snapshots.MANIFEST).read_bytes()
    assert data == policy.shared(rec).read_bytes()
    assert json.loads(data)["source_storage"] == "ssd" and snapshots.MANIFEST not in json.loads(data)["files"]
    policy.shared(rec).unlink()  # crash immediately before the shared record publishes
    policy.publish(rec, writer, "global_step49")
    assert writer.call_count == 1 and data == policy.shared(rec).read_bytes()
    acknowledge(policy, rec, src)
    shutil.rmtree(src)
    policy.publish(rec, writer, "global_step49")
    assert writer.call_count == 1 and not src.exists()
    with pytest.raises(ValueError, match="rollback"):
        policy.publish(rec | {"snapshot_id": "b" * 32}, writer, "global_step49")
    with pytest.raises(ValueError, match="learner|Learner"):
        policy.publish(rec, writer, "global_step48")


def test_incomplete_archive_receipt_cannot_release_source(policy):
    rec = boundary(policy)
    policy.publish(rec, write, "global_step49")
    dest = policy.stage / RUN / "step_50"
    acknowledge(policy, rec, dest)
    path = policy.shared(rec, archive=True)
    d = json.loads(path.read_bytes())
    d["sha256"].pop("model.safetensors")
    d.pop("receipt_sha256")
    d["receipt_sha256"] = snapshots.sha(snapshots.encoded(d))
    path.write_bytes(snapshots.encoded(d))
    with pytest.raises(ValueError, match="Incomplete archive"):
        policy.publish(rec, Mock(), "global_step49")


@pytest.mark.parametrize("expected_host", [None, "other-archive.example"])
def test_archive_receipt_requires_expected_host(policy, expected_host):
    rec = boundary(policy)
    policy.publish(rec, write, "global_step49")
    source = policy.stage / RUN / "step_50"
    acknowledge(policy, rec, source)
    policy.archive_host = expected_host
    with pytest.raises(ValueError, match="Archive receipt does not match"):
        policy.publish(rec, Mock(), "global_step49")
    assert source.is_dir()


def test_partial_retry_and_canonical_final_once(policy):
    rec = boundary(policy, 400)
    calls = []

    def interrupted(path):
        calls.append(path)
        (Path(path) / "model.safetensors").write_bytes(b"incomplete")
        raise RuntimeError("interruption")

    with pytest.raises(RuntimeError, match="interruption"):
        policy.publish(rec, interrupted, "global_step49")
    assert not policy.shared(rec).exists()

    def retry(path):
        assert not (Path(path) / "model.safetensors").exists()
        calls.append(path)
        write(path)

    policy.publish(rec, retry, "global_step49")
    policy.publish(rec, lambda _: pytest.fail("rewrote completed final"), "global_step49")
    assert calls == [str(policy.output)] * 2 and not list(policy.stage.glob("*/step_*"))
    assert json.loads(policy.shared(rec).read_bytes())["source_storage"] == "final"


def test_preexisting_final_is_never_adopted_or_overwritten(policy):
    policy.output.mkdir()
    (policy.output / "model.safetensors").write_bytes(b"foreign")
    with pytest.raises(ValueError, match="preexisting"):
        policy.publish(boundary(policy, 400), lambda _: pytest.fail("called writer"), "global_step49")
    assert (policy.output / "model.safetensors").read_bytes() == b"foreign"


@pytest.mark.parametrize("media", [("ssd", "ssd"), ("tmpfs", "ssd"), ("tmpfs", "tmpfs")])
def test_successive_exports_return_before_archive(policy, tmp_path, monkeypatch, media):
    policy.spill = tmp_path / "ram"
    policy.spill.mkdir()
    selected = None

    def space(path):
        disk_tight = selected == "tmpfs" and not Path(path).is_relative_to(policy.spill)
        return SimpleNamespace(f_bavail=150 if disk_tight else 250, f_blocks=500, f_frsize=snapshots.GIB)

    monkeypatch.setattr(snapshots.os, "statvfs", space)
    monkeypatch.setattr(snapshots, "cgroup_room", lambda *_: 100 * snapshots.GIB)
    monkeypatch.setattr(snapshots.time, "sleep", lambda _: pytest.fail("waited despite available storage"))
    for step, selected in zip((50, 100), media):
        record = boundary(policy, step)
        policy.publish(record, write, "global_step49")
        assert not policy.shared(record, archive=True).exists()
        assert json.loads(policy.shared(record).read_bytes())["source_storage"] == selected
    for step, selected in zip((50, 100), media):
        assert (policy.roots()[selected] / RUN / f"step_{step}" / snapshots.MANIFEST).exists()


def test_pressure_waits_only_at_save_then_admits_with_old_source_intact(policy, tmp_path, monkeypatch):
    policy.spill = tmp_path / "ram"
    policy.spill.mkdir()
    first, second = boundary(policy), boundary(policy, 100)
    policy.publish(first, write, "global_step49")
    monkeypatch.setattr(
        snapshots.os,
        "statvfs",
        lambda p: SimpleNamespace(
            f_bavail=500 if Path(p).is_relative_to(policy.spill) else 150, f_blocks=500, f_frsize=snapshots.GIB
        ),
    )
    budget = [0]
    monkeypatch.setattr(snapshots, "cgroup_room", lambda *_: budget[0])

    def capacity_changes(_):
        assert budget[0] == 0 and not policy.shared(second).exists()
        # Waiting on capacity releases the writer lock.
        with (policy.stage / ".writer.lock").open("rb") as lock:
            snapshots.fcntl.flock(lock, snapshots.fcntl.LOCK_EX | snapshots.fcntl.LOCK_NB)
        budget[0] = 100 * snapshots.GIB

    monkeypatch.setattr(snapshots.time, "sleep", capacity_changes)
    policy.publish(second, write, "global_step49")
    assert (policy.stage / RUN / "step_50").exists()
    ram = policy.spill / RUN / "step_100"
    acknowledge(policy, second, ram)
    ram.rename(ram.with_name(".reclaim-100-example"))
    policy.publish(second, lambda _: pytest.fail("rewrote acknowledged export"), "global_step49")


def test_orphan_catalog_repaired_without_delaying_next_export(policy, monkeypatch):
    first = boundary(policy)
    policy.publish(first, write, "global_step49")
    record = policy.shared(first).read_bytes()
    policy.shared(first).unlink()
    monkeypatch.setattr(snapshots.time, "sleep", lambda _: pytest.fail("blocked on earlier publication"))
    policy.publish(boundary(policy, 100), write, "global_step49")
    assert policy.shared(first).read_bytes() == record


def test_other_arm_keeps_its_partial_and_published_snapshot(policy, monkeypatch):
    other = policy.stage / "ds_ngu_s1_audit1"
    other.mkdir()
    older = other / "step_350"
    older.mkdir()
    partial = other / ".step_100-interrupted.partial"
    partial.mkdir()
    snapshots.durable_record(policy.catalog / "offline-eval-producers" / other.name / "step_350.json", b"fixture")
    monkeypatch.setattr(snapshots.time, "sleep", lambda _: pytest.fail("blocked on other arm"))
    policy.publish(boundary(policy), write, "global_step49")
    assert older.is_dir() and partial.is_dir()
    conflict = policy.stage / RUN / ".step_100-unrelated.partial"
    conflict.mkdir()
    with pytest.raises(ValueError, match="Conflicting partial"):
        policy.publish(boundary(policy, 100), write, "global_step49")


def test_slurm_memory_room_includes_reservations_and_actual_cgroup_usage(tmp_path, monkeypatch):
    proc = tmp_path / "self.cgroup"
    group = Path("system.slice/compute-node_slurmstepd.scope/job_12345/step_15/user/task_0")
    proc.write_text(f"0::/{group}\n")
    root = tmp_path / "cgroup"
    task = root / group
    task.mkdir(parents=True)
    job = task.parents[2]
    step = task.parents[1]
    for p, used, peak in ((job, 250, 270), (step, 185, 205), (task, 5, 8)):
        (p / "memory.max").write_text("max")
        (p / "memory.current").write_text(str(used * snapshots.GIB))
        (p / "memory.peak").write_text(str(peak * snapshots.GIB))
    monkeypatch.setenv("SLURM_JOB_ID", "12345")
    monkeypatch.setenv("SLURM_STEP_ID", "15")
    answers = {
        ("job", "12345"): "JobId=12345 JobState=RUNNING AllocTRES=cpu=32,mem=384G,node=1,gres/gpu=4",
        ("step", "12345.15"): "StepId=12345.15 State=RUNNING TRES=cpu=32,mem=300G,node=1,gres/gpu=4",
    }

    def control(args, **kw):
        assert args[:2] == ["scontrol", "show"] and args[-1] == "-o"
        return answers[tuple(args[2:4])]

    monkeypatch.setattr(snapshots.subprocess, "check_output", control)
    assert snapshots.cgroup_room(proc_cgroup=proc, hierarchy=root) == 95 * snapshots.GIB
    baseline = {}
    assert snapshots.cgroup_room(0, baseline, proc_cgroup=proc, hierarchy=root) == 95 * snapshots.GIB
    assert snapshots.cgroup_room(12 * snapshots.GIB, baseline, proc_cgroup=proc, hierarchy=root) == 83 * snapshots.GIB
    (task / "memory.max").write_text(str(10 * snapshots.GIB))
    assert snapshots.cgroup_room(proc_cgroup=proc, hierarchy=root) == 2 * snapshots.GIB
    (task / "memory.max").write_text("max")
    monkeypatch.setenv("SLURM_STEP_ID", "999")
    with pytest.raises(ValueError, match="Unverified Slurm"):
        snapshots.cgroup_room(proc_cgroup=proc, hierarchy=root)
    monkeypatch.delenv("SLURM_JOB_ID")
    with pytest.raises(ValueError, match="No verified finite"):
        snapshots.cgroup_room(proc_cgroup=proc, hierarchy=root)


def test_torn_weights_cannot_publish(policy):
    rec = boundary(policy)

    def corrupt(path):
        write(path)
        (Path(path) / "model.safetensors").write_bytes(b"x" * 40)

    with pytest.raises(Exception, match="header"):
        policy.publish(rec, corrupt, "global_step49")
    assert not policy.shared(rec).exists()


def test_float32_recorded_counter_is_not_used_as_exact_cost():
    assert snapshots.counter_matches(float(np.float32(16777219)), 16777219)
    assert not snapshots.counter_matches(16777310, 16777219)
    assert not snapshots.counter_matches(0, 1)
