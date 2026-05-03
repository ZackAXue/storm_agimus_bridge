# Diffuser Into Cosmik Container — Design Spec

**Date:** 2026-05-03
**Status:** Draft (pending implementation plan)
**Scope:** Inference-time integration of the Franka-trained diffusion model + Precision Head from `arm-dp/pb_diff_uncertainty/` into the running `cosmik-mppi` container, alongside STORM MPPI. No Dockerfile changes, no training, no `pytorch_mppi`.

## 1. Goal

Make the existing Franka diffusion checkpoints and Precision Head (PH) checkpoints under `/workspace/arm-dp/pb_diff_uncertainty/logs/` runnable from inside the cosmik-mppi container, so they can later be wired into a STORM-MPPI pipeline (separate spec).

Concretely, after this work:

- `PYTHONPATH=/workspace/pb_diff:/workspace/pb_diff/pb_diff_envs python3 -c "import diffuser; from diffuser.models.precision import PBDiffPrecisionHead"` succeeds.
- A Franka PH checkpoint (`precision_head_franka7d_real_handeye_diff95k_r64/2026-05-03_19-02-58/`) loads into Python and runs a forward pass on a synthetic trajectory tensor.
- A Franka diffusion checkpoint (`franka7d-real-handeye-q-cmd-v0/`) instantiates and runs one denoising step on a synthetic conditioning vector.
- `import storm_kit` and a STORM smoke test still pass, unchanged.

### 1.1 Why these choices

- **No `pip install -e diffuser`.** Diffuser has no packaging metadata (`/workspace/arm-dp/pb_diff_uncertainty/diffuser/` is just `__init__.py` + 4 subpackages, copied raw from upstream). Adding `setup.py` and editable-installing it would invite pip's resolver to bump dependencies of the cosmik env; using `PYTHONPATH` avoids the resolver entirely.
- **System Python, not pixi.** Cosmik's ROS 2, `storm_kit`, and `linear_feedback_controller_msgs` Python bindings are tied to `/usr/bin/python3` (built by colcon/ament). A pixi-managed parallel env can't be imported from a ROS 2 node and vice versa, defeating the integration goal. Versions of the Python deps that matter (torch 2.11.0+cu128, numpy 1.26.4, scipy 1.15.3, einops 0.8.2) are already an exact match between cosmik's system Python and `arm-dp/pixi.lock`, so the compatibility argument for pixi is moot.
- **Drop `diff_mppi/`.** The only files in diffuser that import `pytorch_mppi` are `diffuser/guides/diff_mppi/{planner_loop.py, planner_loop_ph.py, mppi_time_varying.py}`. Excluding that subpackage from the copy removes the only `pytorch_mppi` dependency. STORM MPPI is the controller in cosmik.
- **Symlink logs, don't copy.** Checkpoints are multi-GB; trained configs reference paths via `diffusion_loadpath: 'f:diffusion/...'` inside the log root. A read-only symlink keeps configs working without duplication.

## 2. Non-goals (explicit)

- Modifying the host-side cosmik `docker/Dockerfile` or `scripts/build_all.sh`. All changes live in the bind-mounted `/workspace/`. Baking diffuser into the image is a follow-up after the env is proven stable.
- Any training. Inference only.
- The `diffuser/guides/diff_mppi/` subpackage and `pytorch_mppi`.
- Wiring diffuser into a ROS 2 node, into STORM's `MPPI.mean_action` warm-start, or into the agimus bridge. Those are downstream specs.
- `wandb` online logging and `mediapy` video rendering. Both are inference-optional and defer.
- Touching `arm-dp/` or its pixi env.

## 3. Source layout

After this work, `/workspace/` gains exactly these new paths:

```
/workspace/pb_diff/
├── diffuser/                   # copied from arm-dp/pb_diff_uncertainty/diffuser/
│   ├── __init__.py
│   ├── datasets/
│   ├── models/                 # includes models/precision/ (PH lives here)
│   ├── utils/
│   └── guides/                 # WITHOUT guides/diff_mppi/ (excluded from copy)
├── pb_diff_envs/               # copied from arm-dp/pb_diff_uncertainty/pb_diff_envs/
│   ├── setup.py                # left in place but not executed (we don't `pip install -e .` it)
│   └── pb_diff_envs/           # the actual importable package — `import pb_diff_envs` resolves here
├── logs -> /workspace/arm-dp/pb_diff_uncertainty/logs   # symlink
├── activate.sh                 # source this to set PYTHONPATH (see §4)
├── cosmik_freeze_before.txt    # snapshot of `pip freeze` taken before any install
├── installed_extras.txt        # one line per `pip install --no-deps` we ran
└── README.md                   # how to use, what we changed, how to roll back
```

Nothing else under `/workspace/` is modified. No files in `/usr/`, `/opt/`, or `~` are touched except via `pip install` of the gap packages listed in §5.

`pb_diff_envs/` is copied even though we're inference-only, because dataset normalizers / joint limit constants (`FRANKA_MIN`, `FRANKA_MAX`, etc.) may live there and the trained configs may import them. If after wiring up inference we confirm `pb_diff_envs` is unused at inference time, it can be deleted in a follow-up — but not added later, since it's free to keep.

## 4. Activation

`/workspace/pb_diff/activate.sh`:

```bash
# Source this in any shell that wants to import diffuser / pb_diff_envs.
# Does NOT touch ROS 2 or STORM PYTHONPATH already set by the cosmik image.
#
# Two entries are needed:
#   /workspace/pb_diff               -> exposes `import diffuser`
#   /workspace/pb_diff/pb_diff_envs  -> exposes `import pb_diff_envs`
#                                       (because the importable package is the
#                                       INNER pb_diff_envs/, not the wrapper
#                                       dir that holds setup.py)
export PYTHONPATH="/workspace/pb_diff:/workspace/pb_diff/pb_diff_envs:${PYTHONPATH}"
```

Per-script alternative (no shell side-effect):

```bash
PYTHONPATH=/workspace/pb_diff:/workspace/pb_diff/pb_diff_envs python3 your_diffuser_script.py
```

The cosmik image already sets `PYTHONPATH=/workspace/storm`. Prepending `/workspace/pb_diff` and `/workspace/pb_diff/pb_diff_envs` keeps `storm_kit` visible. We never `unset`, never reorder existing entries.

## 5. Dependency strategy

### 5.1 Audit results (read-only, already done)

Cosmik's system Python has, as of audit:

| Package | cosmik version | matches arm-dp pixi? |
|---|---|---|
| torch | 2.11.0+cu128 | ✅ exact |
| numpy | 1.26.4 | ✅ exact |
| scipy | 1.15.3 | ✅ exact |
| h5py | 3.16.0 | ✅ exact |
| einops | 0.8.2 | ✅ exact |
| tqdm | 4.67.3 | ✅ exact |
| matplotlib | 3.10.8 | close (arm-dp: 3.10.9) |
| imageio | 2.37.2 | close (arm-dp: 2.37.3) |
| pillow | 11.0.0 | close (arm-dp: 12.1.1) |
| safetensors | 0.7.0 | ✅ exact |
| omegaconf | 2.3.0 | ✅ exact |
| pyyaml | 5.4.1 | older (arm-dp: 6.0.3) — fine for diffuser |

Snapshot lives at `/tmp/cosmik_freeze_before.txt` (200 lines total) and will be copied to `/workspace/pb_diff/cosmik_freeze_before.txt` as part of the install.

### 5.2 Gap packages — install order

Install **one at a time**, each with `pip install --no-deps PKG==VERSION` (versions from `arm-dp/pixi.toml`), running the verification protocol (§6) after each.

**Tier A — required for `import diffuser` and basic forward pass:**

1. `typed-argument-parser==1.12.0` (provides `tap` — used by `diffuser/utils/setup.py::Parser`)
2. `gitpython==3.1.49` (provides `git` — used by `diffuser/utils/git_utils.py`)
3. `colorama==0.4.6` (used by `diffuser/utils/setup.py`)
4. `termcolor==3.3.0` (used widely)
5. `pandas==2.3.3` (used by some renderers / eval scripts)

**Tier B — required if `pb_diff_envs` is imported (gym env registration):**

6. `gym==0.26.2`
7. `gym-notices==0.1.0`
8. `pybullet==3.2.7` (Kuka envs only — Franka envs may not need it; install on demand)
9. `pyquaternion==0.9.9`
10. `transforms3d==0.4.2`
11. `imageio-ffmpeg==0.6.0`

**Tier C — defer unless explicitly needed:**

12. `wandb==0.26.1` — only if a script must log online; otherwise set `WANDB_MODE=disabled`. Risky because of its transitive deps (protobuf, sentry-sdk, setproctitle); install only with explicit user approval.
13. `mediapy==1.2.6` — for video output. Optional.

Installing Tier A unblocks `import diffuser` and PH inference. Tier B unblocks env-dependent code paths. Each tier is verified independently; we stop and reassess at the first failure.

### 5.3 Why `--no-deps`

Pip's resolver, given a fresh dep, will look at *every* transitive requirement and prefer to upgrade existing packages to satisfy the new constraint. Even one unintended bump to `numpy`, `protobuf`, or `setuptools` can break STORM, ROS 2 message bindings, or `colcon`'s ability to rebuild a package. `--no-deps` skips that resolution: only the named package is installed, at the exact version we specified. If a `--no-deps` install reveals a missing transitive at runtime, we install it explicitly — also `--no-deps`, also pinned — making each version change deliberate.

### 5.4 Out-of-scope deps

These appear in `arm-dp/pixi.toml` but **will not be installed** here:

- All `nvidia-*-cu12` wheels — already provided by cosmik's torch installation.
- `triton` — already present.
- `cuda-bindings`, `cuda-toolkit`, `cuda-pathfinder` — cosmik uses CUDA from the base image, not pip wheels.
- All `pytorch_mppi`, `GP-MPPI`, `log-MPPI_ros` — diff_mppi excluded.

## 6. Verification protocol

Run after every install step (Tier A items 1–5, then Tier B items 6–11).

### 6.1 Health check

```bash
pip check                                                    # zero output = clean
python3 -c "import storm_kit; from storm_kit.mpc.task.reacher_task import ReacherTask; print('storm ok')"
python3 -c "import torch; assert torch.cuda.is_available(); print('cuda ok')"
```

If any of these fail, immediately uninstall the most recent package and stop. Do not proceed to the next install.

### 6.2 ROS 2 sanity

```bash
source /opt/ros/humble/setup.bash
python3 -c "import rclpy; from linear_feedback_controller_msgs.msg import Control; print('ros ok')"
```

Run once after Tier A complete and once after Tier B complete. Catches the case where a package quietly broke ROS 2 Python message bindings (most likely culprits: a `protobuf` or `numpy` bump from an unintended transitive).

### 6.3 Diffuser import milestone (after Tier A)

```bash
PYTHONPATH=/workspace/pb_diff:/workspace/pb_diff/pb_diff_envs python3 -c "
import diffuser
from diffuser.models.precision import PBDiffPrecisionHead
from diffuser.models.diffusion_pb import GaussianDiffusionPB
from diffuser.models.temporal_cond import TemporalUnet_WCond
print('diffuser ok')
"
```

### 6.4 Checkpoint-loading milestone (final)

```bash
PYTHONPATH=/workspace/pb_diff:/workspace/pb_diff/pb_diff_envs python3 /workspace/pb_diff/scripts/smoke_load_franka_ph.py
```

The smoke script (we'll write as part of the implementation plan) does:

1. Load `franka7d-real-handeye-q-cmd-v0/.../diffusion/.../state_*.pt` and reconstruct the `GaussianDiffusionPB`.
2. Load `precision_head_franka7d_real_handeye_diff95k_r64/2026-05-03_19-02-58/state_*.pt` and reconstruct the PH.
3. Run one diffusion denoising step and one PH forward on a synthetic `[B=1, T=horizon, dof=7]` tensor.
4. Print output shapes. No CUDA OOM, no import error.

This is the "we're done" gate. If it passes, the env is ready for downstream specs to wire diffuser into a ROS 2 node or into the STORM warm-start path.

## 7. Rollback

Failure modes and recovery:

| Symptom | Recovery |
|---|---|
| `pip check` reports a conflict after install | `pip uninstall <last-installed-pkg>`, verify `pip check` clean again. |
| `import storm_kit` fails after install | Same — `pip uninstall` last package, re-run STORM smoke test. |
| ROS 2 message import fails | Compare current `pip freeze` against `cosmik_freeze_before.txt`; uninstall *all* deltas, then reinstall STORM-required packages from the snapshot if needed. |
| Mass corruption (multiple things broken) | Last resort: rebuild container from `cosmik-mppi` image — bind-mounted `/workspace/pb_diff/` survives, but installed pip packages don't. This is why we keep the snapshot. |

`/workspace/pb_diff/installed_extras.txt` records every `pip install --no-deps` we run, so a "uninstall everything we added" loop is a one-liner.

## 8. Implementation phases

The implementation plan (next document) will break this into:

1. **Phase 1 — source copy + activate.sh.** No pip activity. Verifies `import diffuser` *fails* gracefully (missing `tap`), confirming layout is correct.
2. **Phase 2 — Tier A install.** After this, §6.3 passes.
3. **Phase 3 — Tier B install (gated on user need).** Only run if the smoke script in §6.4 reports `ImportError` for a Tier B package.
4. **Phase 4 — checkpoint smoke script + final milestone.** Authors `scripts/smoke_load_franka_ph.py`, runs it, captures output.

Each phase ends with a commit so rollback is `git revert` + `pip uninstall`.

## 9. Open questions deferred to implementation

- Which exact diffusion checkpoint pairs with the `_r64` PH? The PH config file under that log dir will name its `diffusion_checkpoint:` — we read it during Phase 4, not now.
- Does the trained config reference `pb_diff_envs.environment` at load time? Determines whether Tier B is required or optional. Resolved by trying Phase 4 with only Tier A installed first.
- Should `activate.sh` also set `PB_DIFF_ROOT=/workspace/pb_diff` for trained configs that interpolate it? Check during Phase 4.

These are runtime discoveries, not design decisions, so they don't block this spec.
