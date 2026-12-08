"""Publish weights-only evaluation inputs at acknowledged DeepSpeed boundaries."""

import fcntl
import hashlib
import json
import math
import os
import re
import stat
import struct
import subprocess
import tempfile
import time
import uuid
from pathlib import Path

from safetensors import safe_open

from open_instruct import local_metrics, logger_utils

logger = logger_utils.setup_logger(__name__)

MANIFEST = "offline_eval_snapshot.json"
GIB = 1 << 30
COUNTERS = ("inference_response_tokens", "trained_response_tokens", "trained_rollouts")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def encoded(record):
    return (json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def regular(path):
    st = path.lstat()
    require(stat.S_ISREG(st.st_mode) and st.st_uid == os.getuid(), f"Expected an owned regular file at {path}")
    return st


def durable_record(path, raw):
    """Atomically publish exact bytes without replacing an existing immutable record."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=".publish-")
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            regular(path)
            require(path.read_bytes() == raw, f"Conflicting immutable snapshot record at {path}")
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        os.unlink(temporary)


def inventory(directory):
    files = {}
    for path in directory.iterdir():
        if path.name == MANIFEST:
            continue
        size = regular(path).st_size
        require(size or path.name == ".checkpoint_complete", f"Empty snapshot file {path}")
        files[path.name] = {"size": size}
    require(
        {".checkpoint_complete", "config.json", "tokenizer_config.json", "tokenizer.json"} <= files.keys(),
        f"Incomplete tokenizer, model configuration or completion marker at {directory}",
    )
    index = directory / "model.safetensors.index.json"
    weight_map = json.loads(index.read_bytes())["weight_map"] if index.exists() else None
    weights = set(weight_map.values()) if weight_map is not None else {"model.safetensors"}
    require(
        weights and weights == {name for name in files if name.endswith(".safetensors")},
        f"Incomplete model shards at {directory}",
    )
    for name in weights:
        with safe_open(str(directory / name), framework="np") as shard:
            keys = set(shard.keys())
            require(
                keys and (weight_map is None or keys == {k for k, v in weight_map.items() if v == name}),
                f"Truncated or misindexed policy weights in {name}",
            )
    for name in ("config.json", "tokenizer_config.json", "tokenizer.json"):
        require(isinstance(json.loads((directory / name).read_bytes()), dict), f"Invalid {name}")
    return files


def update_number(tag):
    match = re.fullmatch(r"global_step(\d+)", tag)
    require(match is not None, f"Unexpected physical checkpoint tag {tag}")
    return int(match[1])


def slurm_memory_limit(kind, identifier):
    """Read a single-node reservation in bytes. Slurm's default TRES memory unit is MiB."""
    output = subprocess.check_output(["scontrol", "show", kind, identifier, "-o"], text=True, timeout=10)
    fields = dict(token.split("=", 1) for token in output.split() if "=" in token)
    job = kind == "job"
    require(fields["JobId" if job else "StepId"] == identifier, "Slurm reservation changed")
    require(fields["JobState" if job else "State"] == "RUNNING", "Slurm reservation is inactive")
    tres = dict(token.split("=", 1) for token in fields["AllocTRES" if job else "TRES"].split(","))
    require(tres["node"] == "1", "Cannot infer per-node memory from a multi-node Slurm reservation")
    match = re.fullmatch(r"(\d+)([KMGT]?)", tres["mem"], re.I)
    require(match and int(match[1]) > 0, "Slurm reservation lacks a positive memory limit")
    return int(match[1]) << {"K": 10, "M": 20, "": 20, "G": 30, "T": 40}[match[2].upper()]


def cgroup_room(retained=0, baseline=None, *, proc_cgroup=Path("/proc/self/cgroup"), hierarchy=Path("/sys/fs/cgroup")):
    here = next(row[3:] for row in proc_cgroup.read_text().splitlines() if row.startswith("0::"))
    group = hierarchy / here.lstrip("/")
    job, step = os.getenv("SLURM_JOB_ID"), os.getenv("SLURM_STEP_ID")
    reservations = {}
    if job and step and job.isdecimal() and step.isdecimal():
        job_group = next((p for p in group.parents if p.name == f"job_{job}"), None)
        step_group = next((p for p in (group, *group.parents) if p.name == f"step_{step}"), None)
        require(job_group and step_group and job_group in step_group.parents, "Unverified Slurm memory cgroup")
        reservations[job_group] = slurm_memory_limit("job", job)
        reservations[step_group] = slurm_memory_limit("step", f"{job}.{step}")
    rooms = []
    for path in (group, *group.parents):
        if path == hierarchy.parent:
            break
        limits = [reservations[path]] if path in reservations else []
        if (path / "memory.max").exists():
            limit = (path / "memory.max").read_text().strip()
            if limit != "max":
                limits.append(int(limit))
        if limits:
            current = int((path / "memory.current").read_text())
            peak = path / "memory.peak"
            occupied = max(current, int(peak.read_text())) if peak.exists() else current
            if baseline is not None:
                # Keep the observed pre-export high-water mark available to training
                # while older policies remain resident, including after archival starts.
                occupied = max(occupied, baseline.setdefault(path, occupied) + retained)
            rooms.append(min(limits) - occupied)
    require(rooms, "No verified finite memory limit for tmpfs staging")
    return min(rooms)


def counter_matches(recorded, exact):
    # Scalar metrics pass through float32 on the learners; the snapshot preserves native integer counts.
    if not isinstance(recorded, (int, float)) or not math.isfinite(recorded):
        return False
    return recorded == exact or recorded == struct.unpack("!f", struct.pack("!f", exact))[0]


class SnapshotPublisher:
    def __init__(self, args, restored):
        require(
            args.trainer_backend == "deepspeed" and args.local_eval_every == -1 and not args.eval_on_step_0,
            "Standalone policy export requires DeepSpeed training with local evaluation disabled",
        )
        require(
            args.save_freq == -1
            and args.offline_eval_snapshot_interval > 0
            and args.checkpoint_state_freq > 0
            and args.offline_eval_snapshot_interval % args.checkpoint_state_freq == 0
            and args.num_training_steps % args.checkpoint_state_freq == 0
            and args.checkpoint_state_dir,
            "Keep --save_freq -1; offline export boundaries and the final step must align with native checkpoints",
        )
        require(
            args.local_metrics_dir and args.offline_eval_metadata_dir,
            "Policy snapshots require metric and metadata directories",
        )
        self.run = args.run_name
        require(
            isinstance(self.run, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", self.run), "Invalid run name"
        )
        self.stage = Path(args.offline_eval_snapshot_dir)
        self.catalog = Path(args.offline_eval_metadata_dir)
        self.archive_host = os.environ.get("AS_OFFLINE_EVAL_ARCHIVE_HOST")
        require(
            self.archive_host is None or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.-]*", self.archive_host),
            "Use a hostname in AS_OFFLINE_EVAL_ARCHIVE_HOST",
        )
        require(self.stage.is_absolute() and self.catalog.is_absolute(), "Use absolute snapshot paths")
        self.stage.mkdir(mode=0o700, parents=True, exist_ok=True)
        root = self.stage.lstat()
        require(
            stat.S_ISDIR(root.st_mode) and root.st_uid == os.getuid() and not root.st_mode & 0o022,
            f"Unsafe export staging root {self.stage}",
        )
        self.spill = Path(args.offline_eval_spill_dir) if args.offline_eval_spill_dir else None
        if self.spill is not None:
            require(
                self.spill.parent == Path("/dev/shm") and not self.spill.is_symlink(),
                "Use a real private directory directly under /dev/shm",
            )
            self.spill.mkdir(mode=0o700, exist_ok=True)
            st = self.spill.lstat()
            require(
                st.st_uid == os.getuid() and stat.S_IMODE(st.st_mode) == 0o700 and stat.S_ISDIR(st.st_mode),
                f"Unsafe tmpfs root {self.spill}",
            )
            require(
                any(
                    line.split()[4] == "/dev/shm" and line.split(" - ", 1)[1].startswith("tmpfs ")
                    for line in Path("/proc/self/mountinfo").read_text().splitlines()
                ),
                "Spill outbox is not on tmpfs",
            )
        self.memory_baseline = {}
        self.world_size = args.world_size
        self.output = Path(args.output_dir)
        self.metrics = Path(args.local_metrics_dir)
        self.freq, self.final = args.offline_eval_snapshot_interval, args.num_training_steps
        self.source_id = restored.get("offline_eval_source_id") if restored else uuid.uuid4().hex
        require(
            self.source_id and re.fullmatch(r"[0-9a-f]{32}", self.source_id),
            "Cannot join a preexisting training lineage without its offline snapshot ID",
        )
        self.code = subprocess.check_output(
            ["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "HEAD"], text=True
        ).strip()
        require(re.fullmatch(r"[0-9a-f]{40}", self.code), "Missing training source revision")

    def due(self, step):
        return step > 0 and (step % self.freq == 0 or step == self.final)

    def boundary(self, state, previous_tag, actual, empty_batch):
        step = state["training_step"]
        require(self.due(step) and actual and all(a == actual[0] for a in actual), "Learner ranks disagree at export")
        policy = actual[0]
        require(
            isinstance(policy["model_revision"], str) and re.fullmatch(r"[a-f0-9]{40}", policy["model_revision"]),
            "Offline snapshots require the immutable model revision",
        )
        tag = policy["global_tag"]
        updates, previous = update_number(tag), update_number(previous_tag)
        require(updates >= previous, "Optimizer step went backward")
        skipped = updates == previous
        require(not empty_batch or skipped, "Empty batch changed the optimizer step")
        producer = state["data_prep_actor_state"]
        require(
            producer["last_consumed_step"] == step - 1 and producer["training_step"] == step,
            "Sampler checkpoint is from a different learner step",
        )
        meter = {k: int(producer["compute_meter"][k]) for k in COUNTERS}
        require(all(v >= 0 for v in meter.values()), "Invalid token counters")
        meter["cost"] = meter["inference_response_tokens"] + 3 * meter["trained_response_tokens"]
        path = self.metrics / f"train-{step}.json"
        if not path.exists() and empty_batch:
            local_metrics.write(
                str(self.metrics),
                "train",
                step,
                {
                    "training_step": step,
                    "skipped_update": 1,
                    "optimizer_step": updates,
                    "train_episode": state["train_episode"],
                    "generation_episode": state["generation_episode"],
                    **{f"compute/{k}": v for k, v in meter.items()},
                },
            )
        regular(path)
        raw = path.read_bytes()
        row = json.loads(raw)
        require(
            row["_step"] == step and all(counter_matches(row[f"compute/{k}"], v) for k, v in meter.items()),
            "Metric and frozen sampler costs differ",
        )
        return {
            "schema_version": 1,
            "arm": self.run[3:-10] if re.fullmatch(r"ds_(asv2|ngu|asv2_t1|grpo)_s1_audit1", self.run) else None,
            "run_name": self.run,
            "source_id": self.source_id,
            "snapshot_id": uuid.uuid4().hex,
            "training_step": step,
            "optimizer_step": updates,
            "optimization_steps_done": updates,
            "global_tag": tag,
            "previous_optimizer_step": previous,
            "skipped_update": skipped,
            "compute_cost": meter["cost"],
            "compute_meter": meter,
            "train_metrics_sha256": sha(raw),
            "source_revision": self.code,
            "slurm_step": ".".join(
                [os.environ.get("SLURM_JOB_ID", "local"), os.environ.get("SLURM_STEP_ID", "local")]
            ),
            "model_name_or_path": policy["model_name_or_path"],
            "model_revision": policy["model_revision"],
            "weight_bytes": policy["weight_bytes"],
            "final": step == self.final,
        }

    def shared(self, record, archive=False):
        category = "offline-eval-snapshots" if archive else "offline-eval-producers"
        return self.catalog / category / self.run / f"step_{record['training_step']}.json"

    def archived(self, record, producer):
        path = self.shared(record, archive=True)
        if not path.exists():
            return False
        regular(path)
        receipt = json.loads(path.read_bytes())
        checksum = receipt.pop("receipt_sha256")
        fields = (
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
        receipt_files = json.loads(producer)["files"]
        expected_sizes = {name: item["size"] for name, item in receipt_files.items()} | {MANIFEST: len(producer)}
        require(
            receipt["file_sizes"] == expected_sizes
            and set(receipt["sha256"]) == set(expected_sizes)
            and all(re.fullmatch(r"[a-f0-9]{64}", h) for h in receipt["sha256"].values()),
            "Incomplete archive receipt",
        )
        require(
            checksum == sha(encoded(receipt))
            and receipt["schema"] == 1
            and self.archive_host is not None
            and receipt["archive_host"] == self.archive_host
            and all(receipt[k] == record[k] for k in fields)
            and receipt["sha256"][MANIFEST] == sha(producer),
            f"Archive receipt does not match the restored recovery at {path}",
        )
        return True

    def source(self, path, record, location):
        regular(path / MANIFEST)
        raw = (path / MANIFEST).read_bytes()
        data = json.loads(raw)
        files = data.pop("files")
        require(data.pop("source_storage") == location, "Incorrect snapshot storage in manifest")
        require(data == record and files == inventory(path), f"Conflicting policy export {path}")
        return raw

    def publish(self, record, writer, durable_tag):
        step = record["training_step"]
        require(
            record["run_name"] == self.run
            and record["source_id"] == self.source_id
            and self.due(step)
            and record["final"] == (step == self.final)
            and record["global_tag"] == durable_tag,
            "Learner/native checkpoint and policy export disagree",
        )
        require(
            sha((self.metrics / f"train-{step}.json").read_bytes()) == record["train_metrics_sha256"],
            "Matching train metric was replaced",
        )
        fd = os.open(self.stage / ".writer.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "r+b") as lock:
            while True:
                fcntl.flock(lock, fcntl.LOCK_EX)
                try:
                    if self._publish_available(record, writer):
                        return
                finally:
                    fcntl.flock(lock, fcntl.LOCK_UN)
                logger.info("Waiting for storage headroom for required policy export %s", step)
                time.sleep(10)

    def _publish_available(self, record, writer):
        step = record["training_step"]
        catalog = self.shared(record)
        raw = None
        if catalog.exists():
            regular(catalog)
            raw = catalog.read_bytes()
            require(
                {k: v for k, v in json.loads(raw).items() if k not in {"files", "source_storage"}} == record,
                f"Training rollback conflicts with {catalog}",
            )
            if not record["final"] and self.archived(record, raw):
                return True
        sources = (
            {"final": self.output}
            if record["final"]
            else {medium: root / self.run / f"step_{step}" for medium, root in self.roots().items()}
        )
        existing = [(medium, path) for medium, path in sources.items() if (path / MANIFEST).exists()]
        require(len(existing) <= 1, "Conflicting SSD and tmpfs sources")
        if raw is not None and not existing:
            # Rebuild only at the recorded location if an unarchived source was lost.
            location = json.loads(raw)["source_storage"]
            require(location in sources, f"Configure original {location} snapshot storage")
            sources = {location: sources[location]}
        if existing:
            medium, dest = existing[0]
            try:
                raw = self.source(dest, record, medium)
            except FileNotFoundError:
                # The independent archiver can reclaim an acknowledged source during resume.
                if raw is not None and not record["final"] and self.archived(record, raw):
                    return True
                raise
            durable_record(catalog, raw)
        else:
            if raw is not None and not record["final"] and self.archived(record, raw):
                return True
            if not record["final"]:
                require(not any(os.path.lexists(d) for d in sources.values()), "Unexpected unpublished destination")
            intent = self.catalog / "offline-eval-intents" / self.run / f"step_{step}.json"
            if not intent.exists():
                require(
                    not any(
                        (d / ".checkpoint_complete").exists() or (d.exists() and any(d.glob("*.safetensors")))
                        for d in sources.values()
                    ),
                    "A preexisting export lacks a matching recovery intent",
                )
            durable_record(intent, encoded(record))
            slot = self.admit(record, sources)
            if slot is None:
                return False
            location, dest, work = slot
            if work.exists():
                require(
                    work.is_dir() and not work.is_symlink() and work.stat().st_uid == os.getuid(),
                    f"Unsafe export {work}",
                )
                for p in work.iterdir():
                    regular(p)
            else:
                work.mkdir(mode=0o700, parents=True)
            if not (work / ".checkpoint_complete").exists():
                # Only unpublished shards belonging to this exact native snapshot may be replaced.
                for old in work.glob("*.safetensors"):
                    require(re.fullmatch(r"model(?:-\d+-of-\d+)?\.safetensors", old.name), f"Unexpected shard {old}")
                    old.unlink()
            writer(str(work))
            raw = encoded({**record, "files": inventory(work), "source_storage": location})
            durable_record(work / MANIFEST, raw)
            if not record["final"]:
                work.rename(dest)
                directory = os.open(dest.parent, os.O_RDONLY)
                try:
                    os.fsync(directory)
                finally:
                    os.close(directory)
            durable_record(catalog, raw)

        return True

    def roots(self):
        return {"ssd": self.stage} | ({"tmpfs": self.spill} if self.spill is not None else {})

    def admit(self, record, sources):
        # The independent archiver frees older outbox entries without a subsequent learner step.
        if record["final"]:
            dest = self.output
            if not os.environ.get("ASV2_FUTURE_STORAGE_GUARD"):
                self.check_space(record, "final", dest.parent, dest)
            return "final", dest, dest
        partials = {
            key: dest.parent / f".step_{record['training_step']}-{record['snapshot_id']}.partial"
            for key, dest in sources.items()
        }
        for root in self.roots().values():
            slot = root / self.run
            slot.mkdir(mode=0o700, exist_ok=True)
            require(not slot.is_symlink() and slot.stat().st_uid == os.getuid(), "Unsafe staging directory")

        for medium, root in self.roots().items():
            # Other arms and earlier steps may still be uploading. Each has its own immutable slot.
            for path in (root / self.run).glob(f".step_{record['training_step']}-*.partial"):
                require(path in partials.values(), f"Conflicting partial export {path}")
            for old in root.glob("*/step_*"):
                # The archiver cannot acknowledge a missing producer record. Repair the
                # narrow crash between the atomic local rename and the shared publication.
                name = old.name.removeprefix("step_")
                require(name.isdigit() and not old.is_symlink(), "Unexpected item in policy outbox")
                other = old.parent.name
                producer = self.catalog / "offline-eval-producers" / other / f"step_{name}.json"
                if not producer.exists():
                    intent = self.catalog / "offline-eval-intents" / other / f"step_{name}.json"
                    regular(intent)
                    prior = json.loads(intent.read_bytes())
                    require(
                        prior["run_name"] == other and prior["training_step"] == int(name) and not prior["final"],
                        "Orphaned snapshot identity mismatch",
                    )
                    durable_record(producer, self.source(old, prior, medium))
        partial = [key for key, d in partials.items() if d.exists()]
        require(len(partial) <= 1, "Multiple interrupted local exports")
        for key in partial or list(sources):
            dest, work = sources[key], partials[key]
            if self.check_space(record, key, dest.parent, work):
                return key, dest, work
        return None

    def check_space(self, record, medium, root, work):
        if (work / ".checkpoint_complete").exists():
            return True
        # Only the known unpublished shards are eligible for reuse/truncation below.
        recoverable = 0
        for f in work.glob("*.safetensors"):
            st = regular(f)
            require(
                st.st_nlink == 1 and re.fullmatch(r"model(?:-\d+-of-\d+)?\.safetensors", f.name),
                "Invalid partial export",
            )
            recoverable += min(st.st_blocks * 512, st.st_size)
        want = record["weight_bytes"] + max(GIB, record["weight_bytes"] // 10)
        statv = os.statvfs(root)
        free, total = statv.f_bavail * statv.f_frsize, statv.f_blocks * statv.f_frsize
        if medium == "tmpfs":
            if free + recoverable < want + 4 * GIB:
                return False
            try:
                # Include published, partially written and independently reclaiming slots.
                # A rename can expose an inode twice during traversal. Charge it just once.
                resident = {}
                for member in self.spill.glob("*/*/*"):
                    try:
                        st = member.lstat()
                    except FileNotFoundError:
                        continue
                    if stat.S_ISREG(st.st_mode):
                        resident[st.st_ino] = st.st_blocks * 512
                room = cgroup_room(sum(resident.values()), self.memory_baseline)
            except (OSError, ValueError, KeyError, StopIteration, subprocess.SubprocessError) as error:
                logger.warning("Cannot admit tmpfs export without a verified memory budget: %s", error)
                return False
            # All learner ranks materialize CPU weight dictionaries. Leave staging pages +
            # those copies + 16 GiB in the actual controlling cgroups, and 4 GiB on tmpfs.
            allowed = (
                free + recoverable >= want + 4 * GIB
                and room + recoverable >= want + self.world_size * record["weight_bytes"] + 16 * GIB
            )
            logger.info("Tmpfs export admission: free=%s cgroup_room=%s admitted=%s", free, room, allowed)
        else:
            allowed = free + recoverable - (3 * total + 9) // 10 >= want
            logger.info("SSD export admission: free=%s total=%s admitted=%s", free, total, allowed)
            if medium == "final" and not allowed:
                raise RuntimeError("Insufficient SSD room for the canonical final HF export; native final is complete")
        return allowed
