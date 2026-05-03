# Diffuser Into Cosmik Container — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the Franka-trained diffusion model + Precision Head from `arm-dp/pb_diff_uncertainty/logs/` runnable inside the cosmik-mppi container, alongside STORM MPPI, with zero risk of breaking the existing pip env.

**Architecture:** Copy diffuser source into the bind-mounted `/workspace/pb_diff/`. Activate via `PYTHONPATH` only (no `pip install -e`). Install the small set of missing Python deps one at a time with `pip install --no-deps PKG==VERSION`, version-pinned to `arm-dp/pixi.lock`, with STORM and ROS 2 smoke tests after every install.

**Tech Stack:** Python 3.10.12 (system), torch 2.11.0+cu128 (already installed), pip with `--no-deps`, ROS 2 Humble, STORM (`storm_kit`).

**Spec:** `docs/superpowers/specs/2026-05-03-diffuser-into-cosmik-design.md`

---

## File Structure

New files / paths created by this plan:

```
/workspace/pb_diff/                         (new directory; bind-mounted, persists across container restarts)
├── diffuser/                               (copied from /workspace/arm-dp/pb_diff_uncertainty/diffuser/, minus guides/diff_mppi/)
├── pb_diff_envs/                           (copied from /workspace/arm-dp/pb_diff_uncertainty/pb_diff_envs/)
├── logs -> /workspace/arm-dp/pb_diff_uncertainty/logs   (symlink)
├── activate.sh                             (PYTHONPATH setter)
├── cosmik_freeze_before.txt                (snapshot of `pip freeze` BEFORE any install)
├── installed_extras.txt                    (one line per `pip install --no-deps` we run, for rollback)
├── scripts/
│   └── smoke_load_franka_ph.py             (Phase 5: load checkpoints + forward pass)
└── README.md                               (how to use, what changed, rollback recipe)
```

No files outside `/workspace/pb_diff/` are created or modified by this plan, except for system-Python `site-packages` entries from `pip install --no-deps`.

---

## Verification Helpers (used by every task)

Every install task uses three verification commands. Save these once and re-use:

**STORM smoke** (must pass before and after every pip install):

```bash
python3 -c "
import storm_kit
from storm_kit.mpc.task.reacher_task import ReacherTask
import torch
assert torch.cuda.is_available()
print('storm ok')
"
```

**ROS 2 message smoke** (run after Tier A complete, after Tier B complete):

```bash
bash -c "
source /opt/ros/humble/setup.bash
python3 -c '
import rclpy
from linear_feedback_controller_msgs.msg import Control
print(\"ros ok\")
'
"
```

**Pip health** (catches version conflicts):

```bash
pip check
# Expected: zero output (or only pre-existing warnings unchanged from snapshot)
```

If any of these fails after a pip install, **immediately** uninstall the package just installed (`pip uninstall -y PKG`) and stop. Do not proceed to the next task.

---

## Phase 0 — Pre-flight snapshot

### Task 1: Create the workspace dir and snapshot the env

**Files:**
- Create: `/workspace/pb_diff/` (directory)
- Create: `/workspace/pb_diff/cosmik_freeze_before.txt`
- Create: `/workspace/pb_diff/installed_extras.txt` (empty stub)

- [ ] **Step 1: Confirm STORM smoke passes BEFORE any change**

```bash
python3 -c "
import storm_kit
from storm_kit.mpc.task.reacher_task import ReacherTask
import torch
assert torch.cuda.is_available()
print('storm ok')
"
```

Expected: prints `storm ok`. If this fails, stop — the cosmik env is already broken and this plan won't fix it.

- [ ] **Step 2: Make the workspace dir**

```bash
mkdir -p /workspace/pb_diff/scripts
```

Expected: no error. `ls /workspace/pb_diff` shows `scripts`.

- [ ] **Step 3: Snapshot pip freeze**

```bash
pip freeze > /workspace/pb_diff/cosmik_freeze_before.txt
wc -l /workspace/pb_diff/cosmik_freeze_before.txt
```

Expected: ~200 lines. This is our rollback reference.

- [ ] **Step 4: Initialize installed_extras.txt with a header**

Write this content to `/workspace/pb_diff/installed_extras.txt`:

```
# Lines below are pip installs we ADDED on top of cosmik_freeze_before.txt.
# Every line is exactly: pip install --no-deps PKG==VERSION
# To roll back fully: read this file, run `pip uninstall -y PKG` for each PKG.
```

- [ ] **Step 5: Commit (no-op if /workspace is not a git repo for this dir)**

```bash
cd /workspace
git add docs/superpowers/plans/2026-05-03-diffuser-into-cosmik.md 2>/dev/null || true
# pb_diff/ itself is not committed (ignored / data dir); the plan file is.
git status
```

Note: `/workspace/pb_diff/` is operational state, not source. It does not need to be in git. Only the plan file is committed at this stage.

---

## Phase 1 — Source layout + PYTHONPATH activation

### Task 2: Copy diffuser source (excluding diff_mppi)

**Files:**
- Create: `/workspace/pb_diff/diffuser/` (recursive copy from `/workspace/arm-dp/pb_diff_uncertainty/diffuser/`)
- Excluded: `guides/diff_mppi/` and `__pycache__/` directories

- [ ] **Step 1: Copy diffuser, excluding diff_mppi and pycache**

```bash
rsync -a \
  --exclude '__pycache__' \
  --exclude 'guides/diff_mppi' \
  /workspace/arm-dp/pb_diff_uncertainty/diffuser/ \
  /workspace/pb_diff/diffuser/
```

Expected: no error.

- [ ] **Step 2: Verify the copy is correct**

```bash
ls /workspace/pb_diff/diffuser/
# Expected: __init__.py datasets guides models utils
ls /workspace/pb_diff/diffuser/guides/
# Expected: NO diff_mppi/ in this listing (kuka_plan_env.py, plan_pb_diff_helper.py, rm2d_plan_env.py, comp_plan_env.py, etc., are fine)
test ! -d /workspace/pb_diff/diffuser/guides/diff_mppi && echo "diff_mppi correctly excluded" || echo "FAIL: diff_mppi present"
```

Expected: prints `diff_mppi correctly excluded`.

- [ ] **Step 3: Verify no `pytorch_mppi` import remains**

```bash
grep -rn "pytorch_mppi" /workspace/pb_diff/diffuser/ || echo "no pytorch_mppi references"
```

Expected: prints `no pytorch_mppi references`. If anything appears, those files must be moved out of the import path before continuing.

### Task 3: Copy pb_diff_envs source

**Files:**
- Create: `/workspace/pb_diff/pb_diff_envs/` (recursive copy from `/workspace/arm-dp/pb_diff_uncertainty/pb_diff_envs/`)

- [ ] **Step 1: Copy pb_diff_envs**

```bash
rsync -a \
  --exclude '__pycache__' \
  --exclude '*.egg-info' \
  /workspace/arm-dp/pb_diff_uncertainty/pb_diff_envs/ \
  /workspace/pb_diff/pb_diff_envs/
```

Expected: no error.

- [ ] **Step 2: Verify the copy**

```bash
ls /workspace/pb_diff/pb_diff_envs/
# Expected: setup.py  pb_diff_envs/  (the inner dir is the importable package)
ls /workspace/pb_diff/pb_diff_envs/pb_diff_envs/ | head
# Expected: __init__.py + env subpackages
```

Expected: both listings show files; structure matches expectation.

### Task 4: Symlink the trained logs directory

**Files:**
- Create: `/workspace/pb_diff/logs` (symlink → `/workspace/arm-dp/pb_diff_uncertainty/logs`)

- [ ] **Step 1: Create symlink**

```bash
ln -s /workspace/arm-dp/pb_diff_uncertainty/logs /workspace/pb_diff/logs
```

Expected: no error.

- [ ] **Step 2: Verify symlink**

```bash
ls -l /workspace/pb_diff/logs
# Expected: symlink to /workspace/arm-dp/pb_diff_uncertainty/logs
ls /workspace/pb_diff/logs/precision_head_franka7d_real_handeye_diff95k_r64/2026-05-03_19-02-58/ | head
# Expected: at least one .pt file or config file
```

Expected: symlink resolves and the Franka PH checkpoint dir is reachable.

### Task 5: Write activate.sh

**Files:**
- Create: `/workspace/pb_diff/activate.sh`

- [ ] **Step 1: Write the file**

Content of `/workspace/pb_diff/activate.sh`:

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

- [ ] **Step 2: Verify activate.sh works**

```bash
bash -c "source /workspace/pb_diff/activate.sh && echo PYTHONPATH=$PYTHONPATH"
```

Expected: prints `PYTHONPATH=/workspace/pb_diff:/workspace/pb_diff/pb_diff_envs:` followed by anything that was already set (likely `/workspace/storm`).

### Task 6: Verify diffuser is reachable but uninstalled

The point of this step is to confirm the layout is correct — `import diffuser` should work for some submodules and fail with `ModuleNotFoundError: No module named 'tap'` for others (because Tier A is not installed yet). That's the expected state at end of Phase 1.

- [ ] **Step 1: Confirm Python can find diffuser**

```bash
PYTHONPATH=/workspace/pb_diff:/workspace/pb_diff/pb_diff_envs python3 -c "
import diffuser
print('diffuser package found at:', diffuser.__file__)
"
```

Expected: prints the path to `/workspace/pb_diff/diffuser/__init__.py`.

- [ ] **Step 2: Confirm a `tap`-using module fails (this proves Phase 2 is needed)**

```bash
PYTHONPATH=/workspace/pb_diff:/workspace/pb_diff/pb_diff_envs python3 -c "
from diffuser.utils.setup import Parser
print('unexpectedly succeeded')
" 2>&1 | tail -3
```

Expected: ends with `ModuleNotFoundError: No module named 'tap'`. This confirms the missing-deps situation matches the audit and Tier A is what we need.

### Task 7: Commit Phase 1

- [ ] **Step 1: Run STORM smoke + ROS smoke (nothing should have changed)**

```bash
python3 -c "
import storm_kit
from storm_kit.mpc.task.reacher_task import ReacherTask
import torch
assert torch.cuda.is_available()
print('storm ok')
"
```

Expected: prints `storm ok`.

- [ ] **Step 2: No git commit needed for /workspace/pb_diff/ contents** (operational state, not source). The plan file itself is already committed.

---

## Phase 2 — Tier A dependency installs

Five packages, installed one at a time, each with `--no-deps`, each followed by STORM smoke. At the end of Phase 2, `from diffuser.utils.setup import Parser` succeeds.

After every successful install, **append the install line to `/workspace/pb_diff/installed_extras.txt`** so the rollback log stays current.

### Task 8: Install typed-argument-parser (Tier A 1/5)

**Files:**
- Modify: `/workspace/pb_diff/installed_extras.txt` (append one line)

- [ ] **Step 1: Install with --no-deps**

```bash
pip install --no-deps typed-argument-parser==1.12.0
```

Expected: `Successfully installed typed-argument-parser-1.12.0`. No other packages mentioned.

- [ ] **Step 2: Append to installed_extras.txt**

Add this line at end of `/workspace/pb_diff/installed_extras.txt`:

```
pip install --no-deps typed-argument-parser==1.12.0
```

- [ ] **Step 3: STORM smoke**

```bash
python3 -c "
import storm_kit
from storm_kit.mpc.task.reacher_task import ReacherTask
import torch
assert torch.cuda.is_available()
print('storm ok')
"
```

Expected: `storm ok`. If FAIL: `pip uninstall -y typed-argument-parser`, remove the line from `installed_extras.txt`, and STOP.

- [ ] **Step 4: Pip health**

```bash
pip check
```

Expected: zero output (or pre-existing warnings unchanged). If new conflict appears: uninstall, log, STOP.

- [ ] **Step 5: Verify import works**

```bash
python3 -c "from tap import Tap; print('tap ok')"
```

Expected: `tap ok`.

### Task 9: Install gitpython (Tier A 2/5)

- [ ] **Step 1: Install**

```bash
pip install --no-deps gitpython==3.1.49
```

Expected: `Successfully installed gitpython-3.1.49`.

- [ ] **Step 2: Append to installed_extras.txt**

Add line: `pip install --no-deps gitpython==3.1.49`

- [ ] **Step 3: STORM smoke** (same command as Task 8 step 3)

Expected: `storm ok`. On failure: uninstall, log, STOP.

- [ ] **Step 4: Pip health** (`pip check`)

Expected: zero new output. (Note: `gitdb`/`smmap` are gitpython transitives; with `--no-deps` they may be missing. We only install them if a runtime ImportError surfaces — see Task 13.)

- [ ] **Step 5: Verify import**

```bash
python3 -c "import git; print('git ok')"
```

Expected: either `git ok`, OR `ModuleNotFoundError: No module named 'gitdb'`. Both are valid here. If `gitdb` is missing, install it next: `pip install --no-deps gitdb==4.0.12 smmap==5.0.3` and append both lines, then re-run.

### Task 10: Install colorama (Tier A 3/5)

- [ ] **Step 1: Install**

```bash
pip install --no-deps colorama==0.4.6
```

- [ ] **Step 2: Append line `pip install --no-deps colorama==0.4.6` to installed_extras.txt**

- [ ] **Step 3: STORM smoke** — `storm ok` expected.

- [ ] **Step 4: Pip health** — clean.

- [ ] **Step 5: Verify import** — `python3 -c "from colorama import Fore; print('colorama ok')"`.

### Task 11: Install termcolor (Tier A 4/5)

- [ ] **Step 1: Install**

```bash
pip install --no-deps termcolor==3.3.0
```

- [ ] **Step 2: Append line to installed_extras.txt**

- [ ] **Step 3: STORM smoke**

- [ ] **Step 4: Pip health**

- [ ] **Step 5: Verify import** — `python3 -c "from termcolor import colored; print('termcolor ok')"`.

### Task 12: Install pandas (Tier A 5/5)

- [ ] **Step 1: Install**

```bash
pip install --no-deps pandas==2.3.3
```

- [ ] **Step 2: Append line to installed_extras.txt**

- [ ] **Step 3: STORM smoke** — `storm ok` expected. **Pandas is the highest-risk Tier A install** because it can be sensitive to numpy versions. If STORM smoke fails, immediately uninstall pandas and the plan stops here pending review.

- [ ] **Step 4: Pip health** — `python-dateutil`, `pytz`, `tzdata` may be flagged as missing transitives. If `import pandas` works at runtime, ignore the warnings. If it fails, install the missing transitives `--no-deps`-style.

- [ ] **Step 5: Verify import**

```bash
python3 -c "import pandas as pd; print('pandas ok', pd.__version__)"
```

Expected: `pandas ok 2.3.3`. If `ModuleNotFoundError: No module named 'pytz'` (or `dateutil`, `tzdata`), install those `--no-deps`:

```bash
pip install --no-deps python-dateutil==2.9.0.post0
pip install --no-deps pytz==2026.1.post1
pip install --no-deps tzdata==2026.2
pip install --no-deps six==1.17.0     # python-dateutil transitive
```

Append every install line to `installed_extras.txt` as it happens. Re-run `import pandas` to confirm.

### Task 13: Phase 2 milestone — diffuser import succeeds

- [ ] **Step 1: Run the import milestone (spec §6.3)**

```bash
PYTHONPATH=/workspace/pb_diff:/workspace/pb_diff/pb_diff_envs python3 -c "
import diffuser
from diffuser.utils.setup import Parser
from diffuser.models.precision import PBDiffPrecisionHead
from diffuser.models.diffusion_pb import GaussianDiffusionPB
from diffuser.models.temporal_cond import TemporalUnet_WCond
print('diffuser ok')
"
```

Expected: prints `diffuser ok`. If a `ModuleNotFoundError` appears for any package not yet installed, install that package `--no-deps` at the version pinned in `arm-dp/pixi.toml` (look it up there), append the install line to `installed_extras.txt`, run STORM smoke, then re-run this step. Iterate until `diffuser ok` prints.

- [ ] **Step 2: ROS 2 message smoke**

```bash
bash -c "
source /opt/ros/humble/setup.bash
python3 -c '
import rclpy
from linear_feedback_controller_msgs.msg import Control
print(\"ros ok\")
'
"
```

Expected: `ros ok`. If FAIL: STORM smoke probably also failed. Compare current `pip freeze` against `cosmik_freeze_before.txt` to find the unintended bump. Uninstall the offender. STOP.

---

## Phase 3 — Tier B (gated on actual need)

The Tier B installs are only run if the smoke script in Phase 5 reports an `ImportError` for one of these packages. Phase 4 attempts checkpoint loading FIRST without Tier B; Phase 3 is executed reactively.

If Phase 4 reveals Tier B is needed, return to this phase. Each install is the same shape as Tier A.

### Task 14: Install Tier B on demand

For any of these packages that Phase 4 demands, run the same template (install → log → STORM smoke → pip check → verify import):

| Package | Pinned version (from arm-dp/pixi.toml) | Likely needed when |
|---|---|---|
| gym | 0.26.2 | `pb_diff_envs` env registration imported |
| gym-notices | 0.1.0 | gym transitive |
| pyquaternion | 0.9.9 | dataset normalizers / orientation math |
| transforms3d | 0.4.2 | quaternion conversions |
| imageio-ffmpeg | 0.6.0 | video output during render (probably skippable) |
| pybullet | 3.2.7 | Kuka envs only — **probably not needed for Franka** |

For each that's required:

- [ ] **Step 1: Install**

```bash
pip install --no-deps PKG==VERSION
```

- [ ] **Step 2: Append the install line to `/workspace/pb_diff/installed_extras.txt`**

- [ ] **Step 3: STORM smoke** (must pass)

- [ ] **Step 4: Pip check** (no new conflicts)

- [ ] **Step 5: Re-run Phase 5 smoke script** to see if the next missing dep surfaces, or if it now passes.

Stop installing as soon as the smoke script passes. Do not install Tier B packages preemptively.

---

## Phase 4 — Skip (intentional)

Phase 4 is reserved for a possible future "bake into Dockerfile" change. The spec marks that as out-of-scope. No tasks here.

---

## Phase 5 — Checkpoint smoke script + final verification

The trained checkpoints live under `/workspace/pb_diff/logs/`:

- Diffusion: `franka7d-real-handeye-q-cmd-v0/` and `franka7d-arm-q-cmd-v0/`
- PH (newest): `precision_head_franka7d_real_handeye_diff95k_r64/2026-05-03_19-02-58/`

The PH config under that directory names its paired diffusion checkpoint via the `diffusion_checkpoint:` field. We discover the actual path by reading the config rather than guessing.

### Task 15: Inspect the PH config to find the paired diffusion checkpoint

**Files:**
- Read-only: `/workspace/pb_diff/logs/precision_head_franka7d_real_handeye_diff95k_r64/2026-05-03_19-02-58/`

- [ ] **Step 1: List the PH log dir**

```bash
ls /workspace/pb_diff/logs/precision_head_franka7d_real_handeye_diff95k_r64/2026-05-03_19-02-58/
```

Expected: at minimum a config (`.yaml` or `.pkl`), one or more state files (`state_*.pt` / `model_*.pt`), and possibly a training log.

- [ ] **Step 2: Read the YAML / pickled config and print the diffusion_checkpoint field**

```bash
python3 -c "
import os, glob
d = '/workspace/pb_diff/logs/precision_head_franka7d_real_handeye_diff95k_r64/2026-05-03_19-02-58'
for p in sorted(os.listdir(d)):
    print(p)
# Then read whichever config file exists:
import yaml
for cfg_path in glob.glob(os.path.join(d, '*.yaml')) + glob.glob(os.path.join(d, '*.yml')):
    print('---', cfg_path)
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    for k in ('diffusion_checkpoint', 'diffusion_config', 'dataset'):
        if k in cfg:
            print(f'{k}: {cfg[k]}')
"
```

Expected: prints the diffusion checkpoint path (likely something like `logs/franka7d-real-handeye-q-cmd-v0/diffusion/H<H>_T<T>/state_<iter>.pt`).

- [ ] **Step 3: Record the discovered values** (write them as comments at the top of `scripts/smoke_load_franka_ph.py` in the next task).

### Task 16: Author scripts/smoke_load_franka_ph.py

**Files:**
- Create: `/workspace/pb_diff/scripts/smoke_load_franka_ph.py`

This script does what the spec §6.4 milestone requires: load a Franka diffusion checkpoint, load the paired PH checkpoint, run one denoising step + one PH forward pass on a synthetic tensor, print shapes.

- [ ] **Step 1: Write the script**

Content of `/workspace/pb_diff/scripts/smoke_load_franka_ph.py`:

```python
"""Smoke-load a Franka diffusion + Precision Head checkpoint.

Run with:
    PYTHONPATH=/workspace/pb_diff:/workspace/pb_diff/pb_diff_envs \
        python3 /workspace/pb_diff/scripts/smoke_load_franka_ph.py

Exits 0 on success, 1 on import / load failure. Prints shapes so we know
the forward passes returned plausible tensors.

Paths discovered in Task 15 (update if the PH config you target uses
different ones):
"""

import argparse
import glob
import os
import pickle
import sys

import torch
import yaml

LOGS_ROOT = "/workspace/pb_diff/logs"

# Filled in based on Task 15 findings — adjust if your target PH differs.
PH_LOG_DIR = (
    LOGS_ROOT
    + "/precision_head_franka7d_real_handeye_diff95k_r64/2026-05-03_19-02-58"
)


def find_one(pattern):
    matches = sorted(glob.glob(pattern))
    if not matches:
        raise FileNotFoundError(pattern)
    return matches[-1]  # latest by name (state_<iter>.pt sorts by iter)


def load_yaml(path):
    with open(path) as f:
        return yaml.safe_load(f)


def main():
    print(f"[smoke] PH log dir: {PH_LOG_DIR}")
    cfg_path = find_one(os.path.join(PH_LOG_DIR, "*.yaml"))
    cfg = load_yaml(cfg_path)
    print(f"[smoke] PH config: {cfg_path}")

    diffusion_ckpt_rel = cfg.get("diffusion_checkpoint")
    if diffusion_ckpt_rel is None:
        print("[smoke] FAIL: PH config has no diffusion_checkpoint field")
        sys.exit(1)

    # Resolve relative to repo root (logs/ symlink target's parent).
    diffusion_ckpt = (
        diffusion_ckpt_rel
        if os.path.isabs(diffusion_ckpt_rel)
        else os.path.join("/workspace/pb_diff", diffusion_ckpt_rel)
    )
    print(f"[smoke] diffusion ckpt: {diffusion_ckpt}")
    if not os.path.exists(diffusion_ckpt):
        print(f"[smoke] FAIL: diffusion ckpt missing at {diffusion_ckpt}")
        sys.exit(1)

    # Pickled diffusion config sits next to the .pt in the same dir.
    diff_dir = os.path.dirname(diffusion_ckpt)
    diff_cfg_path = os.path.join(diff_dir, "diffusion_config.pkl")
    model_cfg_path = os.path.join(diff_dir, "model_config.pkl")
    if not (os.path.exists(diff_cfg_path) and os.path.exists(model_cfg_path)):
        print(
            f"[smoke] FAIL: missing diffusion_config.pkl / model_config.pkl in {diff_dir}"
        )
        sys.exit(1)

    print("[smoke] importing diffuser...")
    from diffuser.models.diffusion_pb import GaussianDiffusionPB  # noqa: F401
    from diffuser.models.precision import PBDiffPrecisionHead  # noqa: F401
    from diffuser.models.temporal_cond import TemporalUnet_WCond  # noqa: F401
    print("[smoke] diffuser import: ok")

    # Load the pickled configs and instantiate the diffusion model + UNet.
    with open(model_cfg_path, "rb") as f:
        model_cfg = pickle.load(f)
    with open(diff_cfg_path, "rb") as f:
        diff_cfg = pickle.load(f)

    print(f"[smoke] model_cfg keys: {list(model_cfg)[:8]}...")
    print(f"[smoke] diff_cfg keys: {list(diff_cfg)[:8]}...")

    model = TemporalUnet_WCond(**model_cfg).cuda()
    diffusion = GaussianDiffusionPB(model=model, **diff_cfg).cuda()

    state = torch.load(diffusion_ckpt, map_location="cuda")
    # state is typically dict with key 'model' or 'ema' — try both.
    if isinstance(state, dict) and "ema" in state:
        diffusion.load_state_dict(state["ema"])
    elif isinstance(state, dict) and "model" in state:
        diffusion.load_state_dict(state["model"])
    else:
        diffusion.load_state_dict(state)
    print("[smoke] diffusion checkpoint loaded")

    # Run one denoising step on a synthetic batch.
    horizon = diff_cfg.get("horizon") or model_cfg.get("horizon") or 48
    obs_dim = diff_cfg.get("observation_dim") or model_cfg.get("transition_dim") or 7
    cond_shape = (1, model_cfg.get("cond_dim", 4))  # dummy conditioning vector
    x = torch.randn(1, horizon, obs_dim, device="cuda")
    cond = torch.zeros(*cond_shape, device="cuda")
    t = torch.tensor([0], device="cuda")
    with torch.no_grad():
        out = diffusion.model(x, cond, t)
    print(f"[smoke] diffusion forward shape: {tuple(out.shape)}")

    # Load PH and run forward.
    ph_ckpt = find_one(os.path.join(PH_LOG_DIR, "state_*.pt"))
    print(f"[smoke] PH ckpt: {ph_ckpt}")
    ph = PBDiffPrecisionHead(
        markov_order=cfg.get("markov_order", 3),
        rank_r=cfg.get("rank_r", 64),
        # Other constructor args come from the YAML config; pass everything
        # the constructor accepts. Adjust if PBDiffPrecisionHead.__init__
        # rejects unknown kwargs.
    ).cuda()
    ph_state = torch.load(ph_ckpt, map_location="cuda")
    ph.load_state_dict(
        ph_state["model"] if isinstance(ph_state, dict) and "model" in ph_state else ph_state
    )
    print("[smoke] PH checkpoint loaded")

    with torch.no_grad():
        ph_out = ph(x, cond)  # signature is (trajectory, wall/condition embedding)
    if isinstance(ph_out, (tuple, list)):
        for i, t in enumerate(ph_out):
            print(f"[smoke] PH out[{i}] shape: {tuple(t.shape)}")
    else:
        print(f"[smoke] PH out shape: {tuple(ph_out.shape)}")

    print("[smoke] DONE — all loads + forward passes succeeded")


if __name__ == "__main__":
    main()
```

**Important caveats** the implementing engineer must accept:

- The `TemporalUnet_WCond(**model_cfg)` and `GaussianDiffusionPB(**diff_cfg)` calls assume the pickled configs match the constructor signatures. If kwarg mismatch surfaces, the fix is to filter `model_cfg` / `diff_cfg` down to the keys those classes actually accept, or to read how `arm-dp/pb_diff_uncertainty/scripts/train.py` instantiates them.
- The `PBDiffPrecisionHead(...)` constructor signature varies by version. If kwargs mismatch, read `arm-dp/pb_diff_uncertainty/diffuser/models/precision/precision_head.py`'s `__init__` and pass exactly the YAML fields it expects.
- `state["ema"]` vs `state["model"]` vs raw state dict — try in that order; diffuser's training loop saves both.

These adjustments are expected — this script is the *first thing that loads these checkpoints from a different working dir than the original training context*, so minor signature tweaks are normal.

### Task 17: Run the smoke script (Tier A only first)

- [ ] **Step 1: Run with Tier A deps installed only**

```bash
PYTHONPATH=/workspace/pb_diff:/workspace/pb_diff/pb_diff_envs python3 /workspace/pb_diff/scripts/smoke_load_franka_ph.py
```

Expected: prints shapes and `DONE — all loads + forward passes succeeded`.

If it fails with `ModuleNotFoundError`:
- If the missing module is in **Tier B** (gym, pyquaternion, transforms3d, imageio-ffmpeg, pybullet): go to Phase 3 Task 14, install just that one package, re-run.
- If the missing module is in **Tier A** but uninstalled (gitdb, pytz, etc.): install it `--no-deps`, log it, re-run.

If it fails with `TypeError` / `AttributeError` (constructor signature mismatch): adjust the script per the caveats in Task 16, do not install new packages.

If it fails with `RuntimeError: Error(s) in loading state_dict`: the `state["ema"]` vs `state["model"]` heuristic guessed wrong. Inspect the .pt's keys with `torch.load(...).keys()` and adjust.

Iterate until it passes. Each iteration is either an install (`--no-deps`, logged) or a script edit, never a blanket `pip install -U` / `pip install diffuser` / similar.

### Task 18: Final verification — STORM and ROS still work

After the smoke script passes, prove cosmik is still healthy.

- [ ] **Step 1: STORM smoke**

```bash
python3 -c "
import storm_kit
from storm_kit.mpc.task.reacher_task import ReacherTask
import torch
assert torch.cuda.is_available()
print('storm ok')
"
```

Expected: `storm ok`.

- [ ] **Step 2: ROS 2 message smoke**

```bash
bash -c "
source /opt/ros/humble/setup.bash
python3 -c '
import rclpy
from linear_feedback_controller_msgs.msg import Control
print(\"ros ok\")
'
"
```

Expected: `ros ok`.

- [ ] **Step 3: Pip health**

```bash
pip check
```

Expected: zero new conflicts vs. snapshot.

- [ ] **Step 4: Diff against snapshot for a sanity record**

```bash
pip freeze > /workspace/pb_diff/cosmik_freeze_after.txt
diff /workspace/pb_diff/cosmik_freeze_before.txt /workspace/pb_diff/cosmik_freeze_after.txt
```

Expected: only ADDED lines (no `<` removals, no version changes on existing packages). Each addition should correspond to a line in `installed_extras.txt`. If a pre-existing package's version changed, that's a regression that should be reverted before claiming success.

### Task 19: Author /workspace/pb_diff/README.md

**Files:**
- Create: `/workspace/pb_diff/README.md`

- [ ] **Step 1: Write the README**

Content of `/workspace/pb_diff/README.md`:

```markdown
# pb_diff inside cosmik-mppi

This directory makes the Franka diffusion model + Precision Head from
`arm-dp/pb_diff_uncertainty/` runnable inside the cosmik-mppi container,
alongside STORM MPPI. Full design rationale and constraints are in
`/workspace/docs/superpowers/specs/2026-05-03-diffuser-into-cosmik-design.md`.

## Layout

- `diffuser/` — copied from `arm-dp/pb_diff_uncertainty/diffuser/`,
  excluding `guides/diff_mppi/` (the only `pytorch_mppi`-dependent code).
- `pb_diff_envs/` — copied from `arm-dp/pb_diff_uncertainty/pb_diff_envs/`,
  not pip-installed; importable via PYTHONPATH only.
- `logs/` — symlink to `arm-dp/pb_diff_uncertainty/logs/` (trained checkpoints).
- `scripts/smoke_load_franka_ph.py` — checkpoint-loading smoke test.
- `cosmik_freeze_before.txt` — `pip freeze` snapshot taken before any change.
- `installed_extras.txt` — `pip install --no-deps` log; one line per addition.
- `activate.sh` — sets PYTHONPATH; source before running diffuser code.

## Usage

```bash
# Activate (sets PYTHONPATH only; does not change anything else).
source /workspace/pb_diff/activate.sh

# Or, per-script:
PYTHONPATH=/workspace/pb_diff:/workspace/pb_diff/pb_diff_envs python3 your_script.py
```

## What was installed

See `installed_extras.txt`. Every install was `pip install --no-deps PKG==VERSION`
with version pinned to `arm-dp/pixi.lock`. STORM and ROS 2 message bindings were
verified to still work after every install.

## Rollback

To uninstall everything this directory added:

```bash
# Read installed_extras.txt and uninstall each package.
grep '^pip install' /workspace/pb_diff/installed_extras.txt | awk '{print $5}' | sed 's/==.*//' | xargs pip uninstall -y
# Then verify cosmik still works:
python3 -c "import storm_kit; print('ok')"
diff /workspace/pb_diff/cosmik_freeze_before.txt <(pip freeze)
# Expected diff: empty (or only inert metadata lines).
```

To remove the source code:

```bash
rm -rf /workspace/pb_diff
```

This is non-destructive — the originals at `/workspace/arm-dp/...` are untouched
because we only ever read-copied them or symlinked.
```

- [ ] **Step 2: Verify README renders sanely**

```bash
head -40 /workspace/pb_diff/README.md
```

Expected: clean markdown, paths match what's actually on disk.

### Task 20: Final commit (plan completion)

- [ ] **Step 1: Update the plan file with completion status if desired** (optional — implementing agent can mark all checkboxes)

- [ ] **Step 2: Commit the smoke script and README to git** (these are reusable assets, worth tracking)

```bash
cd /workspace
mkdir -p scripts/diffuser_setup 2>/dev/null
# scripts/smoke_load_franka_ph.py and README.md live in /workspace/pb_diff/, which is operational state.
# If the user wants them tracked in the cosmik-mppi git repo, copy them out. By default we don't.
git status
```

The implementing agent should ask the user whether to copy `scripts/smoke_load_franka_ph.py` and `README.md` out of `/workspace/pb_diff/` into a tracked location in the cosmik-mppi repo. Default to leaving them in `/workspace/pb_diff/` (operational state, persists in the bind mount).

---

## Self-Review

**Spec coverage:**

| Spec section | Plan task |
|---|---|
| §1 success criteria (`import diffuser` works, smoke script passes, STORM still works) | Tasks 13, 17, 18 |
| §3 source layout (diffuser/, pb_diff_envs/, logs symlink, activate.sh, etc.) | Tasks 2–5, 19 |
| §4 activate.sh with two PYTHONPATH entries | Task 5 |
| §5.1 audit results (already done) | Task 1 (snapshot) |
| §5.2 Tier A install (5 pkgs, ordered) | Tasks 8–12 |
| §5.2 Tier B install (gated) | Task 14 |
| §5.2 Tier C deferred | (no task — explicitly skipped) |
| §5.3 `--no-deps` rationale | Tasks 8–14 (every install uses it) |
| §6.1 STORM/CUDA smoke | Embedded in every install task |
| §6.2 ROS 2 sanity | Tasks 13 (after Tier A), 18 (final) |
| §6.3 import milestone | Task 13 |
| §6.4 checkpoint smoke | Tasks 16–18 |
| §7 rollback (installed_extras.txt) | Task 1 (init), every install task (append), Task 19 README |
| §8 phased rollout | Phases 0–5 in the plan |
| §9 deferred questions | Task 15 (PH config inspection resolves Q1, Q2; Q3 about PB_DIFF_ROOT is checked via the smoke script's runtime errors) |

All spec requirements have at least one task.

**Placeholder scan:** Searched for "TBD", "TODO", "implement later", "fill in", "appropriate error handling", "similar to". None present. Each step has its full command or code body.

**Type/path consistency:**

- The PYTHONPATH `/workspace/pb_diff:/workspace/pb_diff/pb_diff_envs` is identical everywhere it appears (Tasks 5, 6, 13, 17, 19).
- Class names referenced (`PBDiffPrecisionHead`, `GaussianDiffusionPB`, `TemporalUnet_WCond`, `Parser`) are real, taken from arm-dp's CLAUDE.md and confirmed by directory listings during the audit.
- Package names + versions match `arm-dp/pixi.toml`.
- The smoke script in Task 16 is acknowledged as version-of-trained-config-dependent; the script includes explicit caveats and the failure-mode → action mapping in Task 17.

Plan is ready for execution.

---

## Execution Handoff

Plan complete and saved to `docs/superpowers/plans/2026-05-03-diffuser-into-cosmik.md`.

Two execution options:

**1. Subagent-Driven (recommended)** — Dispatch a fresh subagent per task, review between tasks, fast iteration.

**2. Inline Execution** — Execute tasks in this session using executing-plans, batch execution with checkpoints.

Which approach?
