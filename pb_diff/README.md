# pb_diff inside cosmik-mppi

This directory makes the Franka diffusion model + Precision Head from
`arm-dp/pb_diff_uncertainty/` runnable inside the cosmik-mppi container,
alongside STORM MPPI. Full design rationale and constraints are in
`/workspace/docs/superpowers/specs/2026-05-03-diffuser-into-cosmik-design.md`.

## Layout

```
/workspace/pb_diff/
├── activate.sh                       # source to set PYTHONPATH
├── cosmik_freeze_before.txt          # baseline pip freeze (200 lines)
├── cosmik_freeze_after.txt           # post-install pip freeze
├── installed_extras.txt              # rollback log; 11 packages added --no-deps
├── diffuser/                         # copied, minus guides/diff_mppi/ (pytorch_mppi-dep)
├── pb_diff_envs/                     # copied; importable inner pkg via PYTHONPATH
├── logs -> /workspace/arm-dp/pb_diff_uncertainty/logs    # symlink
└── scripts/
    └── smoke_load_franka_ph.py       # checkpoint-loading smoke test
```

## Usage

```bash
# Activate (sets PYTHONPATH only).
source /workspace/pb_diff/activate.sh

# Per-script (no shell side-effect):
PYTHONPATH=/workspace/pb_diff:/workspace/pb_diff/pb_diff_envs python3 your_script.py

# Smoke test — loads Franka diffusion + PH, runs forward pass:
cd /workspace/pb_diff && \
    PYTHONPATH=/workspace/pb_diff:/workspace/pb_diff/pb_diff_envs \
    python3 scripts/smoke_load_franka_ph.py
```

The smoke script must run from `/workspace/pb_diff/` (cwd) because the diffuser
`Config` class writes `model_config.txt` to the relative path `logs/...` —
that resolves only via the `logs/` symlink.

## Trained checkpoint pairing (resolved at smoke time)

- **PH:** `logs/precision_head_franka7d_real_handeye_diff95k_r64/2026-05-03_19-02-58/precision_head_epoch1299_best.pt`
- **Diffusion:** `logs/franka7d-real-handeye-q-cmd-v0/diffusion/franka_ddpm_cfg_real_handeye_H64_T100/state_95000.pt`
- Horizon: 64, obs_dim: 7, PH rank_r: 64, markov_order: 1, use_wall_cond: False

Pairing is recorded in the PH's `config.yaml` (`diffusion_checkpoint:` field) —
read it directly rather than guessing if you swap to a different PH variant.

## What was installed

Every install was `pip install --no-deps PKG==VERSION`, version pinned to
`arm-dp/pixi.lock` (which is known-compatible with `torch 2.11.0+cu128`).
After every install, STORM smoke + `pip check` + ROS message import were
verified to still pass.

The 11 packages added are listed in `installed_extras.txt`. Final diff vs.
baseline (`cosmik_freeze_before.txt` → `cosmik_freeze_after.txt`) is **pure
additions, zero version changes** on any pre-existing package.

## Source patches (kept minimal)

One source patch was applied inside our local copy of diffuser (does NOT
touch the upstream `arm-dp/pb_diff_uncertainty/`):

- `diffuser/utils/training_pbdiff.py:14` — `import wandb` wrapped in
  `try/except ImportError` so `wandb` is optional. Inference never calls
  `wandb.log()`; this avoided installing Tier C `wandb` and its many
  transitives.

## Rollback

```bash
# Uninstall everything we added (reads installed_extras.txt):
grep '^pip install' /workspace/pb_diff/installed_extras.txt \
    | awk '{print $5}' | sed 's/==.*//' \
    | xargs pip uninstall -y

# Verify cosmik still works:
python3 -c "import storm_kit; from storm_kit.mpc.task.reacher_task import ReacherTask; print('ok')"

# Confirm freeze matches baseline:
diff /workspace/pb_diff/cosmik_freeze_before.txt <(pip freeze)
# Expected: empty (or only inert metadata lines).
```

To remove the source code:

```bash
rm -rf /workspace/pb_diff
```

This is non-destructive — originals at `/workspace/arm-dp/...` are untouched
because we only ever read-copied them or symlinked.
