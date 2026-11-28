# Reality Check — Team Submission & Training Repo

Lean repo for **Reality Check Robotics Hackathon (London, 28–29 Nov 2026)**.

## Exact Challenge Contract
- **Robot:** Universal Robots **UR12e** (6-DOF) + **Robotiq 2F-140** gripper (1-DOF) → **7 actions @ 20 Hz**
- **Inputs per `/act` step:** `instruction` (text), `goal_image` (RGB target scene), `wrist` / `left` / `right` (3 RGB cameras), `joint_state`
- **Tasks:** **6 fastener tasks (2 public, 4 hidden)** × 4 reps × 60 s sim — pick, place & seat ISO bolts, nuts, and washers into fixture tray, holes, and hex pockets
- **Scoring (Run Rules V7):**
  - Finished: `70 + precision × (5 + 10 × log2(60 / time))` (`<15` if unfinished)
  - Total: `(public + 1.5 × hidden) / 8` → **75% hidden tasks**
- **Eval Constraints:** Pinned image **`rc-policy-v13`** (`Dockerfile` ignored; entrypoint in root `manifest.json`), **NVIDIA RTX PRO 6000 (96 GB)** on Modal, max **107.4 GB** public ungated HF repo loaded offline from `/weights`, **`60 s /act` budget per rep**, **60-min shared team cooldown** (failed runs burn cooldown!).
- **Final:** Top **3 teams** run on the real **UR12e + 2F-140** (Dell GB10, 3D-printed parts) Sunday 15:00.

## Repo Layout
```
├── manifest.json               # Submission entrypoint config (required at root)
├── policy/
│   ├── server.py               # /act policy interface (wrist/left/right + goal_image -> 7D action)
│   ├── runtime.py              # Action chunk smoothing + UR12e/2F-140 safety filter
│   └── weights.py              # Offline /weights pre-flight verifier (never burn a cooldown!)
├── modal_jobs/
│   ├── train_and_eval.py       # Modal live-split app: H100/H200 trainer + parallel L40S eval
│   └── scoring.py              # Exact V7 scoring math + 60-min cooldown / overfit guard
├── data/README.md              # Project Sim dataset + synthetic/FLUX aug quick notes
├── docs/CHEATSHEET.md          # Sponsor credits, APIs, and critical gotchas
└── tests/test_submission.py    # Fast pre-submit gate (run before EVERY submission!)
```

## Quickstart
```bash
cp .env.example .env
uv sync --extra dev
uv run --extra dev pytest -v   # MUST pass before every push/submission
```

## 4-Person Role Split
1. **Policy & Weights:** Wire starter contract into `policy/server.py`, train `pi0.5` + `FLUX 3 Action`/`GR00T N1.7`, verify offline `/weights`.
2. **Modal Live-Split Infra:** Claim Modal credits (see AI Exchange Perks), pre-cache HF models on Volume v2, run `modal_jobs/train_and_eval.py`.
3. **Synthetic Data & DR:** Multiply starter demos across `projectsim/simready-hardware` (204 fasteners + 3 rooms) + 25–30% re-grasp recovery + camera/latency DR.
4. **Visual S2R, Goal-Image & Real-Arm:** BFL `flux-2-klein` background aug (claim BFL access on AI Exchange Perks), `goal_image` conditioning, GB10 latency check for Sunday 15:00.
