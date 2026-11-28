# AGENTS.md — Reality Check Team Repo Rules (Devin & Agents)

## Mission & Exact Spec
- **Robot:** Universal Robots **UR12e** (6-DOF) + **Robotiq 2F-140** gripper → **7D actions @ 20 Hz**.
- **Step inputs (`/act`):** `instruction` (text), `goal_image` (RGB finished scene), 3 live cameras (`wrist`, `left`, `right`), 7D `joint_state`.
- **Tasks:** 6 fastener tasks (**2 public, 4 hidden = 75% of score**) — pick, place, and seat ISO 4017 bolts, ISO 4032 nuts, and ISO 7089 / DIN 125-A washers into fixture tray, holes, and hex pockets.
- **V7 Scoring:** Finished = `70 + precision * (5 + 10 * log2(60 / time))` vs Unfinished `< 15`. **Completion & exact seating precision beat speed 6:1.**
- **Eval Runtime:** Pinned image `rc-policy-v13` on **NVIDIA RTX PRO 6000 (96 GB)** on Modal (`Dockerfile` ignored; entrypoint in root `manifest.json`), single public ungated HF repo (`<= 107.4 GB`) loaded offline from `/weights`, `60 s /act` budget per 60 s rep, **60-min shared team cooldown** (failed runs burn cooldown).
- **Sunday 15:00 Final:** Top 3 sim teams deploy on real **UR12e + 2F-140 (Dell GB10, 3D-printed parts)**.

## Hard Rules (Every Session & Child Session)
1. **Never push directly to `main`:** Always work on a feature branch and open a PR after `uv run --extra dev pytest -v` passes.
2. **Never commit secrets or large weights:** Never commit `.env`, API keys, `.safetensors`, `.pt`, `.mp4`, `.parquet`, or `.usd` files.
3. **Always run pre-submit checks before recommending a submission:**
   - `uv run --extra dev pytest -v` passes.
   - `policy.weights.verify_offline_weights("/path/to/weights")` returns `[]` (0 Git-LFS stubs, 0 external HF repo references).
   - Local Modal OOD V7 score clears `>= +3.0 pts` over current champion AND `max_act_s <= 60.0`.
4. **Always use `goal_image`:** Never drop `goal_image` from policy conditioning or evaluation logs.

## Critical Gotchas (Do Not Repeat These Bugs)
- **`projectsim/simready-hardware`:** Both `PhysX` and `MuJoCo` physics variant sets are **OFF by default** on the root prim — explicitly enable the matching variant set on load or fasteners have no collisions.
- **Modal GPUs:** All Modal GPUs are preemptible — launch long jobs with `modal run --detach`, `SIGTERM`/`SIGINT` `volume.commit()`, and `--resume=true`. Pre-cache HF weights/datasets once on a CPU container into Modal Volume v2 and run GPU workers with `HF_HUB_OFFLINE=1` (prevents HTTP 429 hangs). Use `L40S` for sim/rendering (has RT Cores) and `H100` (free auto-upgrade to H200) for training.
- **BFL FLUX:** `FLUX.1 Depth` and `FLUX.1 Canny` APIs are deprecated. Use `flux-2-klein` / `flux-pro-1.0-fill` / `flux-kontext-pro` and poll the returned `polling_url` verbatim. For `FLUX 3 Action`, check whether `natten >= 0.21.6` is pre-installed in `rc-policy-v13` and bundle all base encoders inside the single public HF repo.
- **LeRobot v3:** Recompute `meta/stats.json` after trimming/deleting episodes; populate `q01`/`q99` quantile stats before `pi05` training.

## Long-Run Reporting Rules
- Post a progress update every **15 minutes**: step, train loss, **live public vs OOD hidden V7 points**, `max_act_s`, and top failure mode.
- Whenever generating or augmenting a dataset, render and post a sample grid of `(wrist, left, right, goal_image)` frames to verify visuals and collisions before launching training.
