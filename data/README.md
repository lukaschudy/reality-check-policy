# Data & Augmentation Quick Notes

1. **Project Sim Public Fasteners + Rooms (`projectsim/simready-hardware`, CC-BY-4.0):**
   - 204 fasteners (M10–M52 ISO 4017 bolts, ISO 4032 nuts, ISO 7089 / DIN 125-A washers × 4 materials) + the exact 3 eval rooms (`workshop.usda`, `CarpetedOfficeFurnished.usdc`, `IndustrialBayWalkaround.usdc`).
   - **CRITICAL:** Both `PhysX` and `MuJoCo` physics variant sets are **OFF by default** on the root prim — enable the variant set on load or parts have no collisions!
2. **Recovery Episodes (25–30% mix):**
   - Perturb pre-grasp XY (±5–20 mm), hex-nut yaw, and flat M10–M18 washer fingertip slips; generate retract → reopen → re-align → re-seat recoveries.
3. **Visual Sim-to-Real (`BFL flux-2-klein`):**
   - Relight frame 0 of fixed cameras (`left`/`right`) once per episode (~$0.014/img) and paste bit-exact robot + fastener foreground masks across all frames (zero flicker, zero pose drift). Include matte 3D-printed plastic textures for Sunday's real arm!
4. **LeRobot v3 Gotchas:**
   - Run `recompute_stats` after trimming/deleting episodes; populate `q01`/`q99` quantile stats before `pi05` training; never let 2,000 sim episodes drown 50 real tele-op demos.
