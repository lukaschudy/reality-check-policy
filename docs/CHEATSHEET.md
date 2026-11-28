# Sponsor Credits & Critical Gotchas

| Sponsor | Credits / Asset | Key Gotcha |
|---|---|---|
| **Modal** | `$500` / person (claim via AI Exchange Perks) → up to `$2,000`/team | All GPUs are preemptible (`--detach`, `SIGTERM` commit, `--resume=true`). Request `gpu="H100"` (free auto-upgrade to H200 141 GB). Pre-cache HF on CPU Volume v2, run GPUs with `HF_HUB_OFFLINE=1`. |
| **Black Forest Labs** | Claim BFL credits via AI Exchange Perks. Ungated `flux-3-action-droid` (3 cams, `variants/sd-fp8r`) | Check if `rc-policy-v13` has `natten>=0.21.6` first! Bundle base VAE + Qwen3-VL inside your single offline HF repo. `FLUX.1 Depth/Canny` APIs are retired — use `flux-2-klein` / `flux-pro-1.0-fill` / `flux-kontext-pro` and poll `polling_url` verbatim. |
| **Kaedim / Project Sim** | `huggingface.co/datasets/projectsim/simready-hardware` + `$100` API code from organizers | `PhysX` and `MuJoCo` physics variant sets are **OFF by default** on root prim! API generates objects only (not rooms). Small M10–M18 nuts/washers need wrist-cam alignment + gentle descent. |
| **LeRobot / HF** | `pi05_base`, `GR00T-N1.7-3B`, `smolvla_base`, `flux-3-action-droid` | Weights must be in your own **public, ungated** HF repo loaded offline from `/weights`. Use `--policy.rtc_training_max_delay=10` + `q01`/`q99` quantile stats for `pi05`. |
| **NVIDIA / Dell** | Sim eval: **RTX PRO 6000 (96 GB, 1,792 GB/s)**. Real final: **Dell GB10 (128 GB, 273 GB/s, ARM64 `sm_121a`)** | Sim has huge VRAM/bandwidth headroom (`107.4 GB` cap, `500 ms`/10-step chunk). On Sunday's GB10, set `TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas`, never FP4 the continuous action head, and verify 20 Hz with RTC. |
| **Cognition (Devin)** | `$200` / person → `$800` team pool! | Captain creates **Devin Teams** (Flex seats, NOT Full seats); teammates add `$200` codes into shared pool. |
| **OpenAI & Prolific** | Personal OpenAI link on Perks; Prolific `AI_TASK_BUILDER_BATCH/COLLECTION` | Never call OpenAI inside `/act` (offline eval). Spend OpenAI on scripted sim experts & failure analysis; spend Prolific on prompt paraphrasing & synthetic QA. |
