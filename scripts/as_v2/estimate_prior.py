"""Estimate a per-prompt pass-rate prior for AS-v2 by sampling each prompt K times (default 128).

Use this when a training dataset has no vendor prior. It adds the columns AS-v2 reads:

    pass_count   int   successes among the K draws
    num_samples  int   K
    pass_rate    str   "pass_count/K" (for humans; the trainer reads the two ints)

plus provenance columns (prior_generator_model, prior_max_tokens, ...). Every other column is kept as is, so the
output is a drop-in training dataset for ``open_instruct/grpo_fast.py --as_v2``.

The prior does not need to come from the model you train, and it does not need to be accurate: a rough pass rate
is enough. To save compute, use a smaller ``--max-tokens`` or a smaller model, and weaken the prior at training time
with ``--as_prior_scale`` if it came from a different model.

Preemption-safe: results are written shard by shard to ``--work-dir``; rerunning the same command skips finished
shards.

Example (4 GPUs, one vLLM engine per GPU):

    uv run python scripts/as_v2/estimate_prior.py \
        --dataset mnoukhov/deepscaler-10k-qwen3-4b-base-32samples-quartiles --split train \
        --model Qwen/Qwen3-4B-Base --chat-template qwen_instruct_user_boxed_math \
        --num-samples 128 --max-tokens 8192 --num-engines 4 \
        --work-dir "$AS_ROOT/prior_work/deepscaler" \
        --output-parquet "$AS_DATA/deepscaler_prior128.parquet"

DeepScaleR rows use the released AS-VM verifier shared with training. Its unresolved outcomes are recorded
and excluded from both pass counts and graded sample counts. Other math rows keep the standard MathVerifier.
"""

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from datasets import Dataset, load_dataset

from open_instruct.deepscaler_grader import GRADER_VERSION, grade_response, is_deepscaler_dataset
from open_instruct.qwen_math_template import QWEN_INSTRUCT_USER_BOXED_MATH


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, help="HF dataset name, or a local .parquet / .jsonl file")
    p.add_argument("--split", default="train")
    p.add_argument("--model", required=True, help="Model that generates the draws (need not be the trained model)")
    p.add_argument("--model-revision", help="Pinned revision of both model and tokenizer")
    p.add_argument("--chat-template", default="qwen_instruct_user_boxed_math", help="open-instruct chat template name")
    p.add_argument("--num-samples", type=int, default=128, help="Draws per prompt (K)")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--max-tokens", type=int, default=8192)
    p.add_argument("--num-engines", type=int, default=1, help="Independent vLLM engines (one per GPU at tp=1)")
    p.add_argument("--tensor-parallel-size", type=int, default=1)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    p.add_argument("--shard-size", type=int, default=512, help="Prompts per checkpointed shard")
    p.add_argument("--limit", type=int, default=None, help="Only the first N rows (for a dry run)")
    p.add_argument(
        "--only-missing",
        action="store_true",
        help="Keep existing pass_count/num_samples where present and only sample rows that lack them",
    )
    p.add_argument(
        "--save-completions",
        action="store_true",
        help="Journal response text, draw index, seed and grading outcome in each atomic shard",
    )
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--work-dir", required=True, help="Directory for per-shard results (enables resume)")
    p.add_argument("--output-parquet", required=True, help="Where to write the dataset with the prior columns")
    p.add_argument("--push-to-hub", default="", help="Optional HF dataset repo to push the result to")
    return p.parse_args()


def load_rows(dataset: str, split: str, limit: int | None) -> Dataset:
    if dataset.endswith(".parquet"):
        ds = load_dataset("parquet", data_files=dataset, split="train")
    elif dataset.endswith(".jsonl") or dataset.endswith(".json"):
        ds = load_dataset("json", data_files=dataset, split="train")
    else:
        ds = load_dataset(dataset, split=split)
    if limit is not None:
        ds = ds.select(range(min(limit, len(ds))))
    return ds


def user_messages(sample: dict[str, Any]) -> list[dict[str, str]]:
    """Same prompt the trainer builds: all messages except a trailing assistant answer."""
    messages = sample.get("messages")
    if isinstance(messages, list) and messages:
        if len(messages) > 1 and messages[-1].get("role") == "assistant":
            messages = messages[:-1]
        return [{"role": m["role"], "content": m["content"]} for m in messages]
    prompt = sample.get("prompt")
    if isinstance(prompt, str) and prompt.strip():
        return [{"role": "user", "content": prompt}]
    raise ValueError("row has neither `messages` nor `prompt`")


def build_prompts(ds: Dataset, model: str, chat_template: str, model_revision: str | None = None) -> list[str]:
    from transformers import AutoTokenizer  # noqa: PLC0415

    if chat_template == "qwen_instruct_user_boxed_math":
        template = QWEN_INSTRUCT_USER_BOXED_MATH
    else:
        from open_instruct.dataset_transformation import CHAT_TEMPLATES  # noqa: PLC0415

        if chat_template not in CHAT_TEMPLATES:
            raise ValueError(f"unknown chat template {chat_template}")
        template = CHAT_TEMPLATES[chat_template]
    tok = AutoTokenizer.from_pretrained(model, revision=model_revision)
    tok.chat_template = template
    return [tok.apply_chat_template(user_messages(row), add_generation_prompt=True, tokenize=False) for row in ds]


def shard_path(work_dir: str, shard: int) -> str:
    return os.path.join(work_dir, f"shard_{shard:05d}.jsonl")


def check_shard_manifest(args: argparse.Namespace, ds: Dataset) -> None:
    fields = (
        "dataset",
        "split",
        "limit",
        "only_missing",
        "model",
        "model_revision",
        "chat_template",
        "seed",
        "num_samples",
        "temperature",
        "top_p",
        "max_tokens",
        "shard_size",
        "num_engines",
        "tensor_parallel_size",
    )
    manifest = {key: getattr(args, key) for key in fields}
    source = Path(args.dataset)
    if source.is_file():
        with source.open("rb") as stream:
            manifest["dataset_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    else:
        manifest["dataset_fingerprint"] = ds._fingerprint
    manifest["deepscaler_grader"] = GRADER_VERSION
    if args.save_completions:
        manifest["save_completions"] = True
    directory = Path(args.work_dir)
    path = directory / "args.json"
    if not path.exists():
        if any(directory.glob("shard_*.jsonl")):
            raise ValueError("prior shards have no manifest; use a new --work-dir")
        # Publish a fully written manifest before sampling. Another run can only win with the same settings.
        with tempfile.NamedTemporaryFile(mode="w", dir=directory, delete=False) as f:
            json.dump(manifest, f, indent=2)
        try:
            os.link(f.name, path)
        except FileExistsError:
            pass
        finally:
            os.unlink(f.name)
    if json.loads(path.read_text()) != manifest:
        raise ValueError("prior shards belong to another dataset or sampling configuration; use a new --work-dir")


class PriorEngine:
    """One vLLM engine. The same code runs directly or inside a multi-engine Ray actor."""

    def __init__(self, args: argparse.Namespace) -> None:
        os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
        from vllm import LLM, SamplingParams  # noqa: PLC0415

        self.args = args
        self.sampling_params = SamplingParams
        self.legacy_verifier = None
        self.llm = LLM(
            model=args.model,
            revision=args.model_revision,
            tokenizer_revision=args.model_revision,
            tensor_parallel_size=args.tensor_parallel_size,
            distributed_executor_backend="uni" if args.tensor_parallel_size == 1 else "mp",
            dtype="bfloat16",
            gpu_memory_utilization=args.gpu_memory_utilization,
            enable_prefix_caching=True,
            seed=args.seed,
        )

    def pass_counts(self, items: list[tuple[int, str, str | dict, str]]) -> list[dict[str, Any]]:
        args = self.args
        # vLLM offsets the per-parent seed by the child index. Split positions, including
        # rows skipped by --only-missing, keep all seed ranges stable across shards/restarts.
        params = [
            self.sampling_params(
                n=args.num_samples,
                temperature=args.temperature,
                top_p=args.top_p,
                max_tokens=args.max_tokens,
                seed=args.seed + row * args.num_samples,
            )
            for row, _, _, _ in items
        ]
        outputs = self.llm.generate([prompt for _, prompt, _, _ in items], params, use_tqdm=False)
        records = []
        for (row, _, label, dataset), request, param in zip(items, outputs, params, strict=True):
            if sorted(draw.index for draw in request.outputs) != list(range(args.num_samples)):
                raise RuntimeError(f"row {row} did not return each requested draw exactly once")
            deepscaler = is_deepscaler_dataset(dataset)
            if not deepscaler and self.legacy_verifier is None:
                from open_instruct.ground_truth_utils import MathVerifier  # noqa: PLC0415

                self.legacy_verifier = MathVerifier()
            passes = resolved = tokens = 0
            saved = []
            for draw in request.outputs:
                if deepscaler:
                    grade = grade_response(draw.text, label)
                    score = grade.verified_score(label)
                    status, reason = grade.status, grade.reason
                else:
                    result = self.legacy_verifier(tokenized_prediction=[], prediction=draw.text, label=label)
                    score = int(result.score > 0)
                    status, reason = ("correct" if score else "wrong"), "MathVerifier"
                if score is not None:
                    resolved += 1
                    passes += score
                tokens += len(draw.token_ids)
                if args.save_completions:
                    saved.append(
                        {
                            "draw_index": draw.index,
                            "seed": param.seed + draw.index,
                            "text": draw.text,
                            "num_tokens": len(draw.token_ids),
                            "finish_reason": draw.finish_reason,
                            "grade_status": status,
                            "grade_reason": reason,
                            "score": score,
                        }
                    )
            record = {
                "row": row,
                "pass_count": passes,
                "num_samples": resolved,
                "mean_response_tokens": tokens / args.num_samples,
            }
            if args.save_completions:
                record["completions"] = sorted(saved, key=lambda draw: draw["draw_index"])
            records.append(record)
        return records


def main() -> None:
    args = parse_args()
    os.makedirs(args.work_dir, exist_ok=True)
    ds = load_rows(args.dataset, args.split, args.limit)
    if not len(ds) or min(args.num_samples, args.shard_size, args.num_engines, args.tensor_parallel_size) < 1:
        raise ValueError("expected a nonempty input and positive sample, shard, engine and tensor-parallel sizes")
    check_shard_manifest(args, ds)
    if "ground_truth" not in ds.column_names:
        raise ValueError(f"dataset needs a `ground_truth` column, has {ds.column_names}")
    todo = list(range(len(ds)))
    if args.only_missing and "pass_count" in ds.column_names and "num_samples" in ds.column_names:
        todo = [i for i, (c, n) in enumerate(zip(ds["pass_count"], ds["num_samples"])) if c is None or n is None]
    if args.only_missing and "prior_replay_status" in ds.column_names:
        invalid = [i for i in todo if ds[i]["prior_replay_status"] != "needs_generation"]
        if invalid:
            raise ValueError(f"Archived prior replay needs review before fresh generation on rows {invalid[:10]}")
    print(f"{len(ds)} rows, {len(todo)} need sampling")

    shards = [todo[i : i + args.shard_size] for i in range(0, len(todo), args.shard_size)]
    pending = [s for s in range(len(shards)) if not os.path.exists(shard_path(args.work_dir, s))]
    print(f"{len(shards)} shards, {len(pending)} still to do")

    if pending:
        needed = [r for shard in pending for r in shards[shard]]
        prompts = dict(
            zip(
                needed,
                build_prompts(ds.select(needed), args.model, args.chat_template, args.model_revision),
                strict=True,
            )
        )
        if args.num_engines == 1:
            engine = PriorEngine(args)
        else:
            import ray  # noqa: PLC0415

            ray.init(ignore_reinit_error=True, runtime_env={"env_vars": dict(os.environ)})
            remote_engine = ray.remote(num_gpus=args.tensor_parallel_size)(PriorEngine)
            engines = [remote_engine.remote(args) for _ in range(args.num_engines)]
        for done_count, s in enumerate(pending, start=1):
            rows = shards[s]
            items = [(r, prompts[r], ds[r]["ground_truth"], ds[r].get("dataset", "math")) for r in rows]
            if args.num_engines == 1:
                results = engine.pass_counts(items)
            else:
                chunks = [items[i :: args.num_engines] for i in range(args.num_engines)]
                futures = [e.pass_counts.remote(c) for e, c in zip(engines, chunks) if c]
                results = [record for chunk in ray.get(futures) for record in chunk]
            tmp = shard_path(args.work_dir, s) + f".{os.getpid()}.tmp"
            with open(tmp, "w") as f:
                for record in sorted(results, key=lambda r: r["row"]):
                    if args.save_completions:
                        row = record["row"]
                        record["source_row_index"] = ds[row].get("source_row_index", row)
                    f.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            os.replace(tmp, shard_path(args.work_dir, s))
            print(f"shard {s} done ({done_count}/{len(pending)})", flush=True)

    counts: dict[int, int] = {}
    resolved_counts: dict[int, int] = {}
    for s in range(len(shards)):
        with open(shard_path(args.work_dir, s)) as f:
            for line in f:
                rec = json.loads(line)
                row, count = rec["row"], rec["pass_count"]
                resolved = rec.get("num_samples", args.num_samples)
                if "num_samples" not in rec and "prior_replay_status" in ds.column_names:
                    raise ValueError(f"missing resolved draw count for audited prior at row {row}")
                if (
                    row in counts
                    or row not in shards[s]
                    or not isinstance(count, int)
                    or not isinstance(resolved, int)
                    or not 0 <= count <= resolved <= args.num_samples
                ):
                    raise ValueError(f"unexpected prior count in shard {s} for row {row}")
                if "prior_replay_status" in ds.column_names and resolved == 0:
                    raise ValueError(f"No resolved fresh draws for audited source row {ds[row]['source_row_index']}")
                if args.save_completions:
                    draws = rec.get("completions", [])
                    scores = [d.get("score") for d in draws]
                    if (
                        rec.get("source_row_index") != ds[row].get("source_row_index", row)
                        or [d.get("draw_index") for d in draws] != list(range(args.num_samples))
                        or any(
                            d.get("seed") != args.seed + row * args.num_samples + i
                            or not isinstance(d.get("text"), str)
                            for i, d in enumerate(draws)
                        )
                        or any(score not in (0, 1, None) for score in scores)
                        or scores.count(1) != count
                        or len(scores) - scores.count(None) != resolved
                    ):
                        raise ValueError(f"Invalid saved completion journal in shard {s} for row {row}")
                counts[row] = count
                resolved_counts[row] = resolved
    missing = [r for r in todo if r not in counts]
    if missing:
        raise RuntimeError(f"{len(missing)} rows have no result; rerun the same command")

    old_counts = ds["pass_count"] if "pass_count" in ds.column_names else [None] * len(ds)
    old_totals = ds["num_samples"] if "num_samples" in ds.column_names else [None] * len(ds)
    new_counts = [counts.get(i, old_counts[i]) for i in range(len(ds))]
    new_totals = [resolved_counts.get(i, old_totals[i]) for i in range(len(ds))]
    for col in ("pass_count", "num_samples", "pass_rate"):
        if col in ds.column_names:
            ds = ds.remove_columns(col)
    ds = ds.add_column("pass_count", new_counts)
    ds = ds.add_column("num_samples", new_totals)
    ds = ds.add_column("pass_rate", [f"{c}/{n}" for c, n in zip(new_counts, new_totals)])
    for column, value in (
        ("prior_generator_model", args.model),
        ("prior_model_revision", args.model_revision),
        ("prior_max_tokens", args.max_tokens),
        ("prior_temperature", args.temperature),
        ("prior_source", "fresh_generation"),
        ("prior_top_p", args.top_p),
        ("prior_chat_template", args.chat_template),
        ("prior_draws", args.num_samples),
    ):
        prior_values = ds[column] if column in ds.column_names else [None] * len(ds)
        values = [value if i in counts else prior_values[i] for i in range(len(ds))]
        if column in ds.column_names:
            ds = ds.remove_columns(column)
        ds = ds.add_column(column, values)

    if "prior_replay_status" in ds.column_names:
        replay_statuses = list(ds["prior_replay_status"])
        for row in counts:
            replay_statuses[row] = "freshly_graded"
        ds = ds.remove_columns("prior_replay_status").add_column("prior_replay_status", replay_statuses)

    grading = list(ds["prior_grader"]) if "prior_grader" in ds.column_names else [None] * len(ds)
    unresolved = list(ds["prior_unresolved"]) if "prior_unresolved" in ds.column_names else [None] * len(ds)
    for row, resolved in resolved_counts.items():
        grading[row] = GRADER_VERSION if is_deepscaler_dataset(ds[row].get("dataset", "math")) else "MathVerifier"
        unresolved[row] = args.num_samples - resolved
    for column, values in (("prior_grader", grading), ("prior_unresolved", unresolved)):
        if column in ds.column_names:
            ds = ds.remove_columns(column)
        ds = ds.add_column(column, values)

    output = Path(args.output_parquet)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp) / output.name
        ds.to_parquet(str(staged))
        os.replace(staged, output)
    rates = [c / n for c, n in zip(new_counts, new_totals) if n]
    print(f"wrote {output}: {len(ds)} rows, {len(rates)} with resolved draws")
    if args.push_to_hub:
        ds.push_to_hub(args.push_to_hub, split="train")


if __name__ == "__main__":
    main()
