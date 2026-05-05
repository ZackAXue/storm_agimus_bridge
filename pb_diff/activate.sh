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
