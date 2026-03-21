# Troubleshooting

## matplotlib TkAgg "headless" error in tmux / ROS 2 launch

**Symptom:**
```
Authorization required, but no authorization protocol specified
ImportError: Cannot load backend 'TkAgg' which requires the 'tk' interactive framework, as 'headless' is currently running
```

**Cause:** `DISPLAY` and `XAUTHORITY` environment variables are not set in the shell session (e.g. after replugging the display cable from motherboard to GPU, or in a new tmux session).

**Fix:**
1. On the host, allow local X connections: `xhost +local:root`
2. Add to `~/.bashrc`:
   ```bash
   export DISPLAY=:1
   export XAUTHORITY=/root/.Xauthority
   ```
3. Verify with: `xdpyinfo -display :1`
4. Restart the ROS 2 launch.
