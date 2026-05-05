"""Smoke-load a Franka diffusion + Precision Head checkpoint.

Run with:
    PYTHONPATH=/workspace/pb_diff:/workspace/pb_diff/pb_diff_envs \
        python3 /workspace/pb_diff/scripts/smoke_load_franka_ph.py

Loads the trained checkpoints, runs one forward pass on a synthetic batch,
prints output shapes. Exits 0 on success.

Pairing (resolved from PH config.yaml):
    PH:        precision_head_franka7d_real_handeye_diff95k_r64/2026-05-03_19-02-58/
                  precision_head_epoch1299_best.pt
    Diffusion: franka7d-real-handeye-q-cmd-v0/diffusion/
                  franka_ddpm_cfg_real_handeye_H64_T100/state_95000.pt
    Horizon:   64
    obs_dim:   7  (Franka joint angles)
    PH:        D=448, T=64, rank_r=64, markov_order=1, use_wall_cond=False
"""

import pickle

import torch
import yaml

LOGS_ROOT = "/workspace/pb_diff/logs"
PH_LOG_DIR = f"{LOGS_ROOT}/precision_head_franka7d_real_handeye_diff95k_r64/2026-05-03_19-02-58"
PH_CKPT = f"{PH_LOG_DIR}/precision_head_epoch1299_best.pt"
PH_CONFIG_YAML = f"{PH_LOG_DIR}/config.yaml"

DIFF_DIR = f"{LOGS_ROOT}/franka7d-real-handeye-q-cmd-v0/diffusion/franka_ddpm_cfg_real_handeye_H64_T100"
DIFF_CKPT = f"{DIFF_DIR}/state_95000.pt"
DIFF_MODEL_CFG = f"{DIFF_DIR}/model_config.pkl"
DIFF_DIFF_CFG = f"{DIFF_DIR}/diffusion_config.pkl"


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[smoke] device: {device}")

    # ---- 1) Imports work end-to-end (this exercises the env we just built) ----
    print("[smoke] importing diffuser modules...")
    from diffuser.models.precision import PBDiffPrecisionHead

    print("[smoke] diffuser imports: ok")

    # ---- 2) Build the diffusion model from pickled Config objects ----
    with open(DIFF_MODEL_CFG, "rb") as f:
        model_cfg = pickle.load(f)
    with open(DIFF_DIFF_CFG, "rb") as f:
        diffusion_cfg = pickle.load(f)
    print(f"[smoke] model_config wraps: {model_cfg._class.__name__}")
    print(f"[smoke] diffusion_config wraps: {diffusion_cfg._class.__name__}")

    unet = model_cfg().to(device)
    diffusion = diffusion_cfg(unet).to(device)
    print(f"[smoke] built {type(diffusion).__name__} (horizon={diffusion.horizon})")

    # ---- 3) Load diffusion weights (EMA copy, higher quality at inference) ----
    diff_state = torch.load(DIFF_CKPT, map_location=device, weights_only=False)
    print(f"[smoke] diffusion ckpt step: {diff_state.get('step', '?')}")
    diffusion.load_state_dict(diff_state["ema"])
    diffusion.eval()
    print("[smoke] diffusion EMA weights loaded")

    # ---- 4) Build PH from YAML config + load weights ----
    with open(PH_CONFIG_YAML) as f:
        ph_yaml = yaml.safe_load(f)
    ph_kwargs = ph_yaml["precision_head"]
    print(f"[smoke] PH kwargs: D={ph_kwargs['D']}, T={ph_kwargs['T']}, rank_r={ph_kwargs['rank_r']}")

    ph = PBDiffPrecisionHead(**ph_kwargs).to(device)
    ph_state = torch.load(PH_CKPT, map_location=device, weights_only=False)
    print(f"[smoke] PH ckpt epoch: {ph_state.get('epoch', '?')}, "
          f"best_metric: {ph_state.get('best_metric', '?')}")
    ph.load_state_dict(ph_state["precision_head"])
    ph.eval()
    print("[smoke] PH weights loaded")

    # ---- 5) Forward passes on a synthetic batch ----
    H = diffusion.horizon                                # 64
    obs_dim = diffusion.observation_dim                  # 7
    B = 1
    x = torch.randn(B, H, obs_dim, device=device)
    cond = {}                                             # inpainting conds, unused for smoke
    # ViT1D expects walls_loc flattened to [B, num_walls * wall_coord_dim].
    walls_loc = torch.randn(
        B, ph_kwargs["num_walls"] * ph_kwargs["wall_coord_dim"], device=device
    )
    start_pos = torch.randn(B, obs_dim, device=device)
    end_pos = torch.randn(B, obs_dim, device=device)

    with torch.no_grad():
        t = torch.zeros(B, dtype=torch.long, device=device)
        unet_out = diffusion.model(
            x, cond, t, walls_loc,
            start_pos=start_pos, end_pos=end_pos,
            use_dropout=False,                            # required: assert not self.training
        )
        print(f"[smoke] diffusion UNet forward: in {tuple(x.shape)} -> out {tuple(unet_out.shape)}")

        ph_out = ph(x)  # use_wall_cond=False per config -> wall args unused
        if isinstance(ph_out, (tuple, list)):
            for i, t_ in enumerate(ph_out):
                shape = tuple(t_.shape) if hasattr(t_, "shape") else type(t_).__name__
                print(f"[smoke] PH out[{i}] shape: {shape}")
        else:
            print(f"[smoke] PH out shape: {tuple(ph_out.shape)}")

    print("[smoke] DONE — diffusion + PH loaded and forward pass succeeded")


if __name__ == "__main__":
    main()
