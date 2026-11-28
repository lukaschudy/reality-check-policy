import json
from pathlib import Path

import numpy as np

from modal_jobs.scoring import RepetitionResult, SubmissionGate, score_repetition, score_suite
from modal_jobs.train_and_eval import build_lerobot_train_cmd
from policy.server import PolicyInput, PolicyServer
from policy.weights import verify_offline_weights


def _dummy_obs() -> PolicyInput:
    return PolicyInput(
        instruction="seat M12 hex nut into the left hex pocket",
        goal_image=np.zeros((224, 224, 3), dtype=np.uint8),
        images={
            "wrist": np.zeros((224, 224, 3), dtype=np.uint8),
            "left": np.zeros((224, 224, 3), dtype=np.uint8),
            "right": np.zeros((224, 224, 3), dtype=np.uint8),
        },
        joint_state=np.zeros((7,), dtype=np.float32),
    )


def test_manifest_json_valid() -> None:
    manifest = json.loads((Path(__file__).resolve().parents[1] / "manifest.json").read_text())
    assert manifest["runtime"] == "rc-policy-v13"
    assert manifest["action_dim"] == 7
    assert manifest["control_hz"] == 20
    assert manifest["cameras"] == ["wrist", "left", "right"]
    assert manifest["uses_goal_image"] is True


def test_policy_server_act_safety_and_budget() -> None:
    # Inject a chunk with an unsafe spike and NaN to confirm safety clamping
    bad_chunk = np.array(
        [
            [5.0, -5.0, 0.0, 0.0, 0.0, 0.0, 2.5],
            [np.nan, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5],
        ],
        dtype=np.float32,
    )
    server = PolicyServer(weights_dir="/tmp/unused", execute_steps=2, blend_steps=0, chunk_fn=lambda _: bad_chunk)
    server.reset()

    a0 = server.act(_dummy_obs())
    assert a0.shape == (7,)
    assert np.all(np.isfinite(a0))
    assert abs(float(a0[0])) <= 0.15 + 1e-6
    assert 0.0 <= float(a0[6]) <= 1.0

    a1 = server.act(_dummy_obs())
    assert np.all(np.isfinite(a1))
    assert server.cumulative_act_s < 1.0


def test_offline_weights_verifier(tmp_path: Path) -> None:
    # Catches missing weights
    assert verify_offline_weights(tmp_path)

    # Catches LFS stub + external HF reference
    (tmp_path / "model.safetensors").write_bytes(b"version https://git-lfs.github.com/spec/v1\noid sha256:abc\n")
    (tmp_path / "config.json").write_text(json.dumps({"base_model_name_or_path": "black-forest-labs/flux-3-action-base"}))
    errs = verify_offline_weights(tmp_path)
    assert any("Git-LFS" in e for e in errs)
    assert any("external repo" in e for e in errs)

    # Passes clean self-contained weights
    (tmp_path / "model.safetensors").write_bytes(b"x" * 2048)
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "pi05"}))
    assert verify_offline_weights(tmp_path) == []


def test_v7_scoring_and_cooldown_gate() -> None:
    assert abs(score_repetition(RepetitionResult("t", False, 0, True, 1.0, 60.0)) - 75.0) < 1e-6
    assert abs(score_repetition(RepetitionResult("t", False, 0, True, 1.0, 30.0)) - 85.0) < 1e-6
    assert abs(score_repetition(RepetitionResult("t", False, 0, True, 1.0, 15.0)) - 95.0) < 1e-6
    assert score_repetition(RepetitionResult("t", False, 0, False, 0.0, 60.0, 1.0)) < 15.0

    reps = [RepetitionResult(f"p{i}", False, 0, True, 1.0, 30.0, act_compute_s=10.0) for i in range(2)] + [
        RepetitionResult(f"h{i}", True, 0, True, 1.0, 15.0, act_compute_s=10.0) for i in range(4)
    ]
    res = score_suite(reps)
    assert abs(float(res["total_points"]) - 92.5) < 1e-6
    assert res["act_budget_ok"] is True

    gate = SubmissionGate(cooldown_s=3600.0, min_gain_pts=3.0)
    assert gate.allow(now_s=100.0, score_pts=50.0, act_budget_ok=True)[0] is True
    gate.record(now_s=100.0, score_pts=50.0)
    assert gate.allow(now_s=200.0, score_pts=80.0, act_budget_ok=True)[0] is False
    assert gate.allow(now_s=4000.0, score_pts=51.0, act_budget_ok=True)[0] is False
    assert gate.allow(now_s=4000.0, score_pts=60.0, act_budget_ok=True)[0] is True


def test_modal_train_cmd_builder() -> None:
    cmd = build_lerobot_train_cmd(
        run_id="r1",
        policy_type="pi05",
        pretrained_path="lerobot/pi05_base",
        dataset_id="org/ds",
        output_dir="/vol/checkpoints/r1",
        resume=True,
    )
    assert "--policy.rtc_training_max_delay=10" in cmd
    assert "--resume=true" in cmd
