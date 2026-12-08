"""CPU integration of the real training loop and final Qwen HF writer with simulated Ray RPCs."""

import threading
from concurrent.futures import Future
from pathlib import Path
from queue import Queue
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

pytest.importorskip("vllm")

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

from open_instruct import grpo_fast
from open_instruct import offline_eval_snapshots as snapshots


def test_skipped_final_native_resume_and_real_qwen_writer(tmp_path, monkeypatch):
    args = SimpleNamespace(
        run_name="ds_ngu_s1_audit1",
        trainer_backend="deepspeed",
        save_freq=-1,
        local_eval_every=-1,
        eval_on_step_0=False,
        world_size=2,
        local_metrics_dir=str(tmp_path / "metrics"),
        offline_eval_snapshot_dir=str(tmp_path / "outbox"),
        offline_eval_spill_dir=None,
        offline_eval_metadata_dir=str(tmp_path / "metadata"),
        offline_eval_snapshot_interval=50,
        checkpoint_state_freq=1,
        num_training_steps=1,
        checkpoint_state_dir=str(tmp_path / "ckpt"),
        output_dir=str(tmp_path / "hf" / "run"),
        with_tracking=False,
        try_launch_beaker_eval_jobs_on_weka=False,
    )
    for path in (Path(args.checkpoint_state_dir), Path(args.local_metrics_dir), Path(args.output_dir).parent):
        path.mkdir()
    torch_model = Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=16,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
        )
    )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"<unk>": 0}, unk_token="<unk>")), unk_token="<unk>"
    )
    cls = grpo_fast.PolicyTrainerRayProcess.__ray_metadata__.modified_class
    learner = object.__new__(cls)
    learner.args = args
    learner.model = SimpleNamespace(module=torch_model, global_steps=0)
    learner.rank = 0
    learner.tokenizer = tokenizer
    learner._model_name_or_path = "Qwen/Qwen3-4B-Base"
    learner._model_revision = "a" * 40
    model, prep, manager = MagicMock(), MagicMock(), MagicMock()
    model.checkpoint_global_tag.remote.side_effect = learner.checkpoint_global_tag
    model.offline_eval_policy_state.remote.side_effect = learner.offline_eval_policy_state
    prep.get_state.remote.return_value = {
        "last_consumed_step": 0,
        "training_step": 1,
        "compute_meter": {"inference_response_tokens": 100, "trained_response_tokens": 0, "trained_rollouts": 0},
    }
    manager.should_stop.remote.return_value = False
    monkeypatch.setattr(grpo_fast.ray, "get", lambda x: x)
    monkeypatch.setattr(grpo_fast.ray, "get_actor", lambda *_: prep)
    monkeypatch.setattr(grpo_fast, "ray_get_with_progress", lambda refs, *a, **k: refs)
    monkeypatch.setattr(grpo_fast, "maybe_update_beaker_description", lambda **_: None)
    monkeypatch.setattr(grpo_fast.utils, "warn_if_low_disk_space", lambda *a, **k: None)
    monkeypatch.setattr(grpo_fast, "is_beaker_job", lambda: False)
    ordinary_step = MagicMock(return_value=(0, 0, 0))
    monkeypatch.setattr(grpo_fast, "one_training_step", ordinary_step)
    monkeypatch.setattr(
        snapshots.os, "statvfs", lambda *_: SimpleNamespace(f_bavail=250, f_blocks=500, f_frsize=2**30)
    )
    monkeypatch.delenv("ASV2_FUTURE_STORAGE_GUARD", raising=False)
    events, client_state = [], {}

    def save_native(path, state):
        client_state.update(state)
        events.append("native")
        (Path(path) / "latest").write_text("global_step0")

    model.save_checkpoint_state.remote.side_effect = save_native

    def interrupt(path, *_):
        events.append("hf")
        raise RuntimeError("simulated exit after native save")

    model.save_model.remote.side_effect = interrupt

    def submit(_fn, _args, _stop, trigger, *_):
        trigger.initial_sync_complete.set()
        return Future()

    def run(start, restore=None):
        return grpo_fast.run_training(
            args=args,
            streaming_config=SimpleNamespace(inflight_updates=True),
            tokenizer=tokenizer,
            train_dataset=[{"x": 1}],
            eval_dataset=None,
            policy_group=SimpleNamespace(models=[model, model]),
            vllm_engines=[],
            generation_configs={},
            resume_training_step=start,
            train_episode=0,
            generation_episode=0,
            eval_episode=0,
            wandb_url="",
            tc=SimpleNamespace(chat_template_name="qwen"),
            stop_event=threading.Event(),
            executor=SimpleNamespace(submit=submit),
            inference_results_Q=None,
            prompt_Q=None,
            eval_prompt_Q=None,
            evaluation_inference_results_Q=None,
            weight_sync_metrics_Q=Queue(),
            actor_manager=manager,
            model_dims=None,
            checkpoint_state=restore,
        )

    with pytest.raises(RuntimeError, match="simulated exit"):
        run(1)
    assert events == ["native", "native", "hf"]
    assert (
        client_state["offline_eval_snapshot"]["skipped_update"]
        and client_state["offline_eval_snapshot"]["optimizer_step"] == 0
    )
    model.save_model.remote.side_effect = learner.save_model
    run(2, client_state)
    assert (
        torch_model.config.model_type
        == Qwen3ForCausalLM.from_pretrained(args.output_dir, local_files_only=True).config.model_type
    )
    assert (Path(args.output_dir) / snapshots.MANIFEST).is_file()
    assert not list(Path(args.offline_eval_snapshot_dir).glob("*/step_*"))
    assert (
        len(list((Path(args.offline_eval_metadata_dir) / "offline-eval-producers" / args.run_name).glob("*.json")))
        == 1
    )
    run(2, client_state)
    assert ordinary_step.call_count == 1 and model.save_model.remote.call_count == 3
