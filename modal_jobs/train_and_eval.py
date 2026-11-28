"""Modal 1.0 live-split app: H100/H200 trainer + parallel L40S async sim evaluation.

Usage (after `modal setup` and redeeming credits via AI Exchange Perks):
  1. Pre-cache weights/dataset once on CPU (avoids HF 429 rate limits on GPUs):
       modal run modal_jobs/train_and_eval.py::precache_hf --repo-id lerobot/pi05_base
  2. Launch detached training with live checkpoint commits + async parallel eval:
       modal run --detach modal_jobs/train_and_eval.py::train_run \
         --run-id pi05_fasteners_v1 --dataset-id YOUR_ORG/YOUR_DATASET
"""

from __future__ import annotations

import os
import shlex
import signal
import subprocess
from pathlib import Path
from typing import Any

try:
    import modal  # type: ignore[import-not-found]

    MODAL_AVAILABLE = True
except ImportError:
    modal = None
    MODAL_AVAILABLE = False

APP_NAME = "rc-team-live-split"
HF_VOL_NAME = "rc-team-hf-cache-v2"
CKPT_VOL_NAME = "rc-team-checkpoints-v2"


def build_lerobot_train_cmd(
    *,
    run_id: str,
    policy_type: str,
    pretrained_path: str,
    dataset_id: str,
    output_dir: str,
    steps: int = 10000,
    save_freq: int = 2000,
    batch_size: int = 8,
    resume: bool = False,
) -> list[str]:
    path_flag = "--policy.path" if policy_type in {"smolvla", "flux3"} else "--policy.pretrained_path"
    cmd = [
        "lerobot-train",
        f"--policy.type={policy_type}",
        f"{path_flag}={pretrained_path}",
        f"--dataset.repo_id={dataset_id}",
        f"--output_dir={output_dir}",
        f"--job_name={run_id}",
        f"--steps={steps}",
        f"--save_freq={save_freq}",
        f"--batch_size={batch_size}",
        "--policy.dtype=bfloat16",
        "--policy.gradient_checkpointing=true",
        "--policy.device=cuda",
    ]
    if policy_type == "pi05":
        cmd.append("--policy.rtc_training_max_delay=10")
    if resume:
        cmd.append("--resume=true")
    return cmd


if MODAL_AVAILABLE:
    image = (
        modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12")
        .pip_install("torch", "torchvision", "accelerate", "huggingface_hub[hf_xet]", "lerobot", "wandb")
    )
    hf_vol = modal.Volume.from_name(HF_VOL_NAME, create_if_missing=True, version=2)
    ckpt_vol = modal.Volume.from_name(CKPT_VOL_NAME, create_if_missing=True, version=2)
    app = modal.App(APP_NAME)

    @app.function(image=image, cpu=4, volumes={"/vol/hf": hf_vol}, timeout=3600)
    def precache_hf(repo_id: str, repo_type: str = "model") -> str:
        """Download HF model or dataset once on cheap CPU so GPU workers run HF_HUB_OFFLINE=1."""
        from huggingface_hub import snapshot_download

        os.environ["HF_HOME"] = "/vol/hf"
        os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
        path = snapshot_download(repo_id=repo_id, repo_type=repo_type)
        hf_vol.commit()
        return path

    @app.function(
        image=image,
        gpu="L40S",
        volumes={"/vol/hf": hf_vol, "/vol/checkpoints": ckpt_vol},
        timeout=900,
    )
    def eval_single_rep(ckpt_path: str, task_id: str, rep_idx: int) -> dict[str, Any]:
        """Run one 60s sim repetition on a cheap L40S worker after reloading Volume v2."""
        ckpt_vol.reload()
        os.environ["HF_HUB_OFFLINE"] = "1"
        # TODO(kickoff): invoke the starter simulator harness here and return RepetitionResult fields.
        return {
            "ckpt_path": ckpt_path,
            "task_id": task_id,
            "rep_idx": rep_idx,
            "status": "plug_in_starter_sim",
        }

    @app.function(image=image, cpu=2, volumes={"/vol/checkpoints": ckpt_vol}, timeout=1200)
    def eval_checkpoint_fanout(ckpt_path: str, task_ids: list[str], reps: int = 4) -> list[dict[str, Any]]:
        """Score all 6 tasks x 4 reps = 24 rollouts in parallel in ~2-3 minutes."""
        jobs = [(ckpt_path, tid, r) for tid in task_ids for r in range(reps)]
        return list(eval_single_rep.starmap(jobs))

    @app.function(
        image=image,
        gpu="H100",  # Modal auto-upgrades free to H200 (141 GB) when available
        volumes={"/vol/hf": hf_vol, "/vol/checkpoints": ckpt_vol},
        timeout=43200,
        retries=modal.Retries(max_retries=4, initial_delay=0.0, backoff_coefficient=1.0),
    )
    def train_run(
        run_id: str,
        dataset_id: str,
        policy_type: str = "pi05",
        pretrained_path: str = "lerobot/pi05_base",
        steps: int = 10000,
        save_freq: int = 2000,
        batch_size: int = 8,
    ) -> dict[str, Any]:
        """Preemption-safe trainer with live Volume commit + non-blocking eval fan-out."""
        out_dir = Path("/vol/checkpoints") / run_id
        out_dir.mkdir(parents=True, exist_ok=True)
        resume = (out_dir / "checkpoints" / "last").exists()

        env = {
            **os.environ,
            "HF_HOME": "/vol/hf",
            "HF_LEROBOT_HOME": "/vol/hf/lerobot",
            "HF_HUB_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1",
        }
        cmd = build_lerobot_train_cmd(
            run_id=run_id,
            policy_type=policy_type,
            pretrained_path=pretrained_path,
            dataset_id=dataset_id,
            output_dir=str(out_dir),
            steps=steps,
            save_freq=save_freq,
            batch_size=batch_size,
            resume=resume,
        )

        def _on_preempt(_sig: int, _frame: Any) -> None:
            ckpt_vol.commit()
            raise SystemExit(143)

        signal.signal(signal.SIGTERM, _on_preempt)
        signal.signal(signal.SIGINT, _on_preempt)

        print("Running:", " ".join(shlex.quote(c) for c in cmd))
        subprocess.run(cmd, env=env, check=True)
        ckpt_vol.commit()

        # Non-blocking async eval trigger on the committed checkpoint
        last_ckpt = str(out_dir / "checkpoints" / "last")
        eval_call = eval_checkpoint_fanout.spawn(
            last_ckpt,
            ["pub_0", "pub_1", "ood_0", "ood_1", "ood_2", "ood_3"],
            4,
        )
        return {"run_id": run_id, "last_ckpt": last_ckpt, "eval_call_id": eval_call.object_id}
