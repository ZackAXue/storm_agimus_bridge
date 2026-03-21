# COSMIK-MPPI Container Troubleshooting Log

## 2026-03-07

### 1. ROS2 workspace not built — `setup.bash` missing

**Problem:** After entering the container, `source /workspace/ros2_ws/install/setup.bash` fails because the file does not exist, and `ros2` commands are not found.

**Root cause:** `scripts/build_inside_docker.sh` cleans the workspace (`rm -rf build install log`) but never runs `colcon build`. Additionally, `docker-compose.yml` mounts the host's `workspace/` over `/workspace`, so even if the build happened during `docker build`, the host directory (without `install/`) takes precedence at runtime.

**Solution:** Build the ROS2 workspace manually inside the container:

```bash
source /opt/ros/humble/setup.bash
cd /workspace/ros2_ws
colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release
source /workspace/ros2_ws/install/setup.bash
```

The volume mount means the built artifacts persist on the host at `~/cosmik-mppi_container/workspace/ros2_ws/install/`.

**File changed:** `scripts/build_inside_docker.sh` — added `colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release` after the `rm -rf build install log` line.

---

### 2. Matplotlib TkAgg backend crash (headless / SSH)

**Problem:** `storm_mppi_planner_node` dies with:

```
ImportError: Cannot load backend 'TkAgg' which requires the 'tk' interactive framework, as 'headless' is currently running
```

**Root cause:** STORM's `finite_difference_cost.py` imports `matplotlib.pyplot` at module level, which tries to initialize the TkAgg backend. Over SSH there is no display server, so it fails.

**Solution:** This requires a display. Run on a local desktop or use SSH with X11 forwarding (`ssh -X`). Note: VSCode's integrated terminal does not reliably forward X11 — use a separate terminal with `ssh -X` instead.

---

### 3. Container not passing `$DISPLAY` to child processes

**Problem:** After running `xhost +local:docker` on the host, entering the container shows `echo $DISPLAY` returns empty.

**Root cause:** `docker-compose.yml` sets `DISPLAY: "${DISPLAY}"` which captures the host's `$DISPLAY` at container **creation** time. If the container was originally created in an SSH session (where `$DISPLAY` is empty), the value stays empty even after switching to a local desktop.

**Solution:** Recreate the container (not the image) from a local desktop session where `$DISPLAY` is set:

```bash
xhost +local:docker
cd ~/cosmik-mppi_container
docker compose -f docker/docker-compose.yml down
docker compose -f docker/docker-compose.yml up -d
bash scripts/run.sh
```

Verify inside the container: `echo $DISPLAY` should show `:0` or `:1`.

---

### 4. PyTorch CUDA kernel incompatibility with RTX 5090

**Problem:** `storm_mppi_planner_node` crashes with:

```
RuntimeError: CUDA error: no kernel image is available for execution on the device
```

**Root cause:** The RTX 5090 (Blackwell architecture) has compute capability `sm_120`. The installed PyTorch 2.5.1+cu124 only supports up to `sm_90`.

**Solution:** The `cu126` wheels do NOT include sm_120. Must use `cu128`:

```bash
pip3 install --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip3 install 'numpy<2' 'pillow==11.0.0'  # restore isaaclab-compatible versions
```

Verify with: `python3 -c "import torch; print(torch.cuda.get_arch_list())"` — should include `sm_120`.

**Note:** isaaclab pins `torch==2.5.1` but this is a soft constraint — the STORM planner does not use IsaacLab directly.
```bash
ERROR: pip's dependency resolver does not currently take into account all the packages that are installed. This behaviour is the source of the following dependency conflicts.
isaaclab 0.34.9 requires torch==2.5.1, but you have torch 2.10.0+cu128 which is incompatible.
isaaclab-rl 0.1.0 requires torch==2.5.1, but you have torch 2.10.0+cu128 which is incompatible.
isaaclab-tasks 0.10.24 requires torch==2.5.1, but you have torch 2.10.0+cu128 which is incompatible.
```
**Status:** Applied — PyTorch 2.10.0+cu128 installed with sm_120 support.

---

### 5. `torch.load` weights_only error after PyTorch upgrade

**Problem:** `storm_mppi_planner_node` crashes in the MPPI optimization subprocess with:

```
_pickle.UnpicklingError: Weights only load failed. ... Unsupported global: GLOBAL storm_kit.mpc.control.mppi.MPPI
```

**Root cause:** PyTorch 2.6+ changed the default of `torch.load` from `weights_only=False` to `weights_only=True`. STORM uses `torch.load` to deserialize full Python objects (not just state dicts), which requires `weights_only=False`.

**Solution:** Added `weights_only=False` to both `torch.load` calls in STORM:

- `storm_kit/mpc/utils/mpc_process_wrapper.py:233`
- `storm_kit/geom/nn_model/robot_self_collision.py:64`

**Status:** Applied.
