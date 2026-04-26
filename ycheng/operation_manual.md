# COSMIK-MPPI 实操手册

> 写给刚接触这个代码库的你。每一步都会告诉你**做什么、为什么、对应哪段代码**。
> 目标：读完这份手册后，你能独立完成"给定3D坐标 → 用COSMIK-MPPI控制机械臂到达该位置"的完整demo。

---

## 目录

1. [整体认知：系统是怎么工作的](#1-整体认知)
2. [环境修复：让这台机器能跑起来](#2-环境修复)
3. [验证STORM核心：不需要仿真也能测试MPPI](#3-验证storm核心)
4. [启动完整仿真：Gazebo + RViz + STORM](#4-启动完整仿真)
5. [发送目标位置：让机器人动起来](#5-发送目标位置)
6. [添加障碍物：测试避障能力](#6-添加障碍物)
7. [开启CaT：从Vanilla MPPI升级到COSMIK-MPPI](#7-开启cat)
8. [Demo速查卡](#8-demo速查卡)

---

## 1. 整体认知

在你动手之前，先搞清楚这个系统的数据流。整个系统就像一条流水线：

```
你（给一个3D坐标）
  ↓  通过 ROS 2 topic "/goal_pose" 发送 PoseStamped 消息
  ↓
STORM MPPI Planner（大脑）
  │  代码位置: ros2_ws/src/storm_agimus_bridge/storm_agimus_bridge/storm_mppi_planner_node.py
  │  它做的事：
  │  1. 接收目标位姿
  │  2. 在GPU上并行模拟1000条候选轨迹
  │  3. 评估每条轨迹的代价（离目标多远、会不会撞东西、关节会不会超限）
  │  4. 用加权平均得到最优控制序列
  │  5. 取第一步的指令发出去
  │  这个过程每秒重复50次（50Hz）
  ↓  通过 ROS 2 topic "/control" 发送 Control 消息
  ↓
Linear Feedback Controller（肌肉）
  │  代码位置: ros2_ws/src/linear-feedback-controller/src/linear_feedback_controller.cpp
  │  它做的事：
  │  以~1000Hz的频率，根据MPPI给的参考轨迹和反馈增益，
  │  计算每个关节需要施加的力矩
  ↓  关节力矩
  ↓
Gazebo 仿真 / 真实机器人
```

### 关键 ROS 2 Topics

| Topic | 消息类型 | 谁发 | 谁收 | 干什么 |
|-------|---------|------|------|--------|
| `/goal_pose` | PoseStamped | 你（或task manager） | STORM planner | 告诉planner目标在哪 |
| `/control` | Control | STORM planner | LFC controller | 前馈力矩 + 反馈增益 + 期望关节状态 |
| `/sensor` | Sensor | LFC controller | STORM planner | 当前关节位置/速度（反馈） |
| `/storm_pick_place/objects_markers` | MarkerArray | object_manager（或你） | STORM planner | 障碍物信息 |

### 你会接触到的关键文件

| 文件 | 你什么时候需要看/改它 |
|------|---------------------|
| `storm/content/configs/mpc/franka_reacher.yml` | 改MPPI参数、开关CaT |
| `storm/content/configs/gym/collision_primitives_3d.yml` | 改静态障碍物 |
| `storm/storm_kit/mpc/control/mppi.py` | 理解MPPI核心算法、CaT实现 |
| `storm/storm_kit/mpc/rollout/arm_reacher.py` | 理解代价函数怎么算 |
| `storm/storm_kit/mpc/cost/pose_cost.py` | 理解目标位姿代价 |
| `storm/storm_kit/mpc/cost/primitive_collision_cost.py` | 理解碰撞代价 |
| `ros2_ws/src/storm_agimus_bridge/.../storm_mppi_planner_node.py` | 理解ROS 2怎么包装STORM |
| `ros2_ws/src/storm_agimus_bridge/config/storm_mppi_planner_params.yaml` | 改ROS桥接参数 |

---

## 2. 环境修复

> **背景**：这个Docker容器的PyTorch是2.11（需要numpy 2.x），但系统自带的scipy、matplotlib、pinocchio是旧版（只兼容numpy 1.x）。我们需要把numpy降到1.x，然后升级scipy和matplotlib来匹配。

### 2.1 检查当前状态

```bash
python3 -c "import numpy; print(f'numpy={numpy.__version__}')"
python3 -c "import scipy; print(f'scipy={scipy.__version__}')"
python3 -c "import torch; print(f'torch={torch.__version__}, CUDA={torch.cuda.is_available()}')"
```

### 2.2 修复依赖

```bash
# 降级numpy到1.x（pinocchio是ROS系统包，只兼容numpy 1.x）
pip3 install "numpy<2"

# 升级scipy（旧版scipy和新版numpy不兼容）
pip3 install --upgrade scipy

# 升级matplotlib
pip3 install --upgrade matplotlib

# 安装缺失的URDF解析器
pip3 install urdf-parser-py

# 删除旧matplotlib残留文件（会导致xacro命令报错）
rm -f /usr/lib/python3/dist-packages/matplotlib-3.5.1-nspkg.pth

# 删除旧mpl_toolkits（和新matplotlib冲突，影响3D绑图）
rm -rf /usr/lib/python3/dist-packages/mpl_toolkits
```

**为什么pinocchio决定了numpy版本？**
pinocchio是用C++编译的ROS系统包（`/opt/ros/humble/lib/python3.10/site-packages/pinocchio`），它在编译时绑定了numpy 1.x的ABI。如果用numpy 2.x，它会崩溃（报`_ARRAY_API not found`）。而storm_mppi_planner_node和pick_place_task_manager_node都import pinocchio，所以这两个节点会直接挂掉。

### 2.3 验证修复

```bash
# 确认所有关键包都能导入
source /opt/ros/humble/setup.bash
python3 -c "import numpy; print(f'numpy {numpy.__version__}')"
python3 -c "import pinocchio; print('pinocchio OK')"
python3 -c "import torch; print(f'torch OK, CUDA={torch.cuda.is_available()}')"
python3 -c "from storm_kit.mpc.task.reacher_task import ReacherTask; print('storm OK')"
```

如果全部输出OK，环境就修好了。

### 2.4 启用X11图形界面

容器里能连宿主机的X Server，但需要授权：

```bash
# 设置显示
export DISPLAY=:1

# 安装xhost工具（如果还没有）
apt-get install -y x11-xserver-utils

# 授权本地连接
xhost +local:
```

**怎么验证？** 跑这个，如果没报错就说明图形界面通了：
```bash
python3 -c "
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
fig, ax = plt.subplots()
ax.set_title('If you see this window, X11 works!')
plt.show(block=False)
plt.pause(2)
plt.close()
print('OK')
"
```

---

## 3. 验证STORM核心

> **目的**：在不启动任何仿真的情况下，验证MPPI控制器本身能正常工作。
> 这一步帮你确认"大脑"是好的，问题不会出在MPPI本身。

### 3.1 运行CaT验证脚本

```bash
cd /workspace/storm
python3 scripts/validate_shifted_cat_primitive_collision.py
```

这个脚本（`scripts/validate_shifted_cat_primitive_collision.py`）做了什么：
- 构建一个小型MPPI控制器（64个粒子、8步horizon，比正常小很多）
- 分别测试：CaT关闭、只开state_bound、两个都开、零权重
- 验证survival probability的数学正确性（单调不增、在[0,1]范围内）
- 验证shifted reward非负

如果看到 `[PASS] shifted-CaT validation complete.`，说明CaT实现没问题。

### 3.2 纯MPPI开环测试

这个测试不需要Gazebo或ROS 2，直接在Python里跑MPPI循环：

```bash
python3 /workspace/ycheng/test_mppi_standalone.py
```

**这个脚本做了什么**（看 `/workspace/ycheng/test_mppi_standalone.py`）：

1. 创建 `ReacherTask`——这会初始化MPPI控制器、加载机器人模型、加载世界障碍物
   - 对应代码：`storm/storm_kit/mpc/task/reacher_task.py` → `ArmTask.init_mppi()`
   - 它会读取配置文件 `franka_reacher.yml`，构建 `ArmReacher` rollout函数和 `MPPI` 控制器

2. 用正运动学算出初始末端位置
   - 对应代码：`storm/storm_kit/differentiable_robot_model/differentiable_robot_model.py` 的 `compute_forward_kinematics()`

3. 设置目标位置：`mpc.update_params(goal_ee_pos=..., goal_ee_rot=...)`

4. 循环100步，每步调用 `mpc.get_command(t_step, state, control_dt)`
   - 这会触发MPPI的完整优化：采样→rollout→代价评估→加权更新
   - 返回期望的关节位置/速度/加速度

5. 把返回的关节命令当作下一步的状态（开环，没有物理仿真）

**关键观察**：你会看到EE位置逐步逼近目标。如果最终误差<5cm，说明MPPI规划器工作正常。

### 3.3 Vanilla vs COSMIK-MPPI 对比

```bash
python3 /workspace/ycheng/test_cosmik_mppi.py
```

这个脚本跑两遍——一次CaT关闭（Vanilla），一次CaT打开（COSMIK）——然后对比误差。

**你应该观察到**：COSMIK-MPPI收敛更好、更稳定，而Vanilla可能会在到达目标后反弹。

### 3.4 带可视化的对比

```bash
python3 /workspace/ycheng/demo_cosmik_mppi.py --compare --target 0.5 0.2 0.4
```

会生成 `/workspace/ycheng/demo_result.png`，包含3D轨迹图和误差收敛曲线。

---

## 4. 启动完整仿真

> **目的**：启动Gazebo物理仿真 + RViz可视化 + STORM MPPI规划器 + 底层控制器。
> 这是明天demo的完整环境。

### 4.1 准备工作

确认X11可用，确认环境已修复（第2节）。

```bash
export DISPLAY=:1
xhost +local:
source /opt/ros/humble/setup.bash
source /workspace/ros2_ws/install/setup.bash
```

### 4.2 启动

```bash
ros2 launch storm_pick_place_demo pick_place_sim_isaacsim.launch.py \
  armed:=true with_rviz:=true
```

**这个launch文件做了什么**（看 `ros2_ws/src/storm_pick_place_demo/launch/pick_place_sim_isaacsim.launch.py`）：

| 启动的东西 | 干什么 |
|-----------|--------|
| Gazebo Ignition | 物理仿真引擎，模拟机器人和重力 |
| robot_state_publisher | 发布机器人URDF，让RViz能显示模型 |
| ros2_control + controllers | 关节状态广播、LFC控制器 |
| RViz2 | 3D可视化 |
| object_manager_node | 发布碰撞障碍物markers |
| storm_mppi_planner_node | MPPI规划器（核心！） |
| pick_place_task_manager_node | 自动pick-and-place任务编排 |

**`armed` 参数的意思**：
- `armed:=true`：planner会发真实控制指令，task manager会自动开始
- `armed:=false`：planner发"保持不动"的指令，task manager待机

### 4.3 等待初始化

启动后需要等约20-30秒。看终端输出，等到这一行：
```
[storm_mppi_planner_node] storm_mppi_planner initialized. Publishing ... at ~50.0 Hz (armed=True).
```
这说明MPPI规划器已经加载好模型、准备就绪。

### 4.4 Kill task manager

**为什么？** task manager启动后会自动执行pick-and-place流程，不断往`/goal_pose`发它预设的目标序列。如果你也在手动发目标，两边会打架，机器人来回乱动。

```bash
# 找到task manager的进程并杀掉
pkill -9 -f "pick_place_task_manager"
```

**验证**：
```bash
# 应该看到storm_mppi_planner在，但pick_place_task_manager不在了
ros2 node list | grep -E "storm|task"
```

现在只有STORM planner在跑，你完全控制`/goal_pose`。

---

## 5. 发送目标位置

### 5.1 发送单个目标

```bash
ros2 topic pub /goal_pose geometry_msgs/msg/PoseStamped "{
  header: {frame_id: 'fer_link0'},
  pose: {
    position: {x: 0.5, y: 0.2, z: 0.4},
    orientation: {x: 1.0, y: 0.0, z: 0.0, w: 0.0}
  }
}" --rate 10
```

**逐个字段解释**：
- `frame_id: 'fer_link0'`：坐标系。`fer_link0`是机器人底座，所有位置都相对于它
- `position: {x, y, z}`：目标位置，单位是米
  - x：前方（0.3~0.8m比较安全）
  - y：左右（正=左，负=右，±0.5m）
  - z：高度（0.1~0.8m，0是桌面高度）
- `orientation: {x, y, z, w}`：末端朝向的四元数。`{1,0,0,0}`表示朝下
- `--rate 10`：每秒发10次。**为什么要持续发？** 因为planner可能在你发消息之前还没订阅上，持续发确保它收到。而且planner每次tick都会读最新的goal

**Ctrl+C 停止发送**。

### 5.2 Franka的工作空间

不是所有位置都能到达。Franka Panda的大致可达范围：

```
      z (高)
      ↑
  0.8 │  ╭──────╮
      │ ╱        ╲
  0.4 │ │ 可达区域 │   ← 大部分demo用这个高度
      │ ╲        ╱
  0.1 │  ╰──────╯     ← 再低就碰桌子了
      └──────────────→ x (前)
     0.0  0.3    0.8

      y (左右): 大约 -0.5 到 +0.5
```

**安全的测试坐标**：
- `[0.4, 0.0, 0.4]` — 正前方中间
- `[0.5, 0.3, 0.5]` — 左前方偏高
- `[0.5, -0.3, 0.5]` — 右前方偏高
- `[0.6, 0.0, 0.3]` — 前方偏低

### 5.3 切换目标

想让机器人去另一个位置？先 Ctrl+C 停掉当前发送，再发新目标：

```bash
# 先停
# （Ctrl+C）

# 发新目标
ros2 topic pub /goal_pose geometry_msgs/msg/PoseStamped "{
  header: {frame_id: 'fer_link0'},
  pose: {
    position: {x: 0.4, y: -0.3, z: 0.5},
    orientation: {x: 1.0, y: 0.0, z: 0.0, w: 0.0}
  }
}" --rate 10
```

---

## 6. 添加障碍物

有两种方式添加障碍物：

### 6.1 方式一：配置文件（静态，需重启）

编辑 `/workspace/storm/content/configs/gym/collision_primitives_3d.yml`：

```yaml
world_model:
  coll_objs:
    sphere: {}     # 球形障碍物写在这里
    cube:
      floor:       # 地板（已有）
        frame: fer_link0
        dims: [3.0, 3.0, 0.01]
        pose: [0.0, 0.0, -0.05, 0, 0, 0, 1.0]
      # 你可以在这里加新的障碍物，比如一面墙：
      my_wall:
        frame: fer_link0
        dims: [0.05, 0.3, 0.3]                    # 长宽高（米）
        pose: [0.4, 0.0, 0.4, 0, 0, 0, 1.0]      # 位置+四元数
```

**注意**：改完配置文件后需要重启整个系统才生效。

但是，ROS 2 launch 使用的世界配置文件不是这个，而是
`storm_mppi_planner_params.yaml` 里指定的 `storm_world: collision_table.yml`。
所以如果要改静态障碍物给ROS 2用，要么改 `collision_table.yml`，
要么把 `storm_world` 参数改成 `collision_primitives_3d.yml`。

### 6.2 方式二：ROS 2 topic（动态，运行时生效）

STORM planner 订阅 `/storm_pick_place/objects_markers` topic。
往这个topic发MarkerArray，planner会实时把新障碍物加入碰撞检测。

对应代码在 `storm_mppi_planner_node.py` 的 `_merge_markers_into_world()` 方法。

```bash
# 发送一个红色方块障碍物，持续以5Hz发送
ros2 topic pub /storm_pick_place/objects_markers \
  visualization_msgs/msg/MarkerArray "{
  markers: [{
    header: {frame_id: 'fer_link0'},
    ns: 'my_obstacle',
    id: 100,
    type: 1,
    action: 0,
    pose: {position: {x: 0.4, y: 0.0, z: 0.4}, orientation: {w: 1.0}},
    scale: {x: 0.05, y: 0.3, z: 0.3},
    color: {r: 1.0, g: 0.0, b: 0.0, a: 1.0}
  }]
}" --rate 5
```

**字段解释**：
- `ns: 'my_obstacle'`：命名空间。planner会忽略 `pp_pick_object` 和 `pp_place_target`（配置在 `storm_mppi_planner_params.yaml` 的 `ignore_collision_namespaces`），其他命名空间都会被当作障碍物
- `type: 1`：CUBE（方块）。`type: 2` 是 SPHERE（球）
- `scale`：障碍物尺寸（对CUBE来说是长宽高）
- `--rate 5`：持续发送。**为什么？** 因为 `object_manager` 节点也在往同一个topic发markers，如果你只发一次，下次 object_manager 发的时候你的障碍物就没了

**重要**：如果你kill掉了object_manager，那发一次（`--once`）就够了。

### 6.3 避障demo的完整流程

```bash
# 1. 先让机器人到起始位置（左边）
ros2 topic pub /goal_pose ... {x: 0.4, y: 0.3, z: 0.5} --rate 10
# 等机器人到了，Ctrl+C

# 2. 在中间放障碍物（持续发送，另开一个终端）
ros2 topic pub /storm_pick_place/objects_markers ... --rate 5

# 3. 发送目标到障碍物另一边（右边）
ros2 topic pub /goal_pose ... {x: 0.4, y: -0.3, z: 0.5} --rate 10
# 观察机器人是否绕过障碍物
```

---

## 7. 开启CaT

> **这是Vanilla MPPI和COSMIK-MPPI的唯一区别。**
> CaT改变的是"碰撞信息怎么影响轨迹选择"的方式。

### 7.1 什么是CaT，为什么需要它

**Vanilla MPPI的做法**：碰撞代价是加法罚项，和任务代价一起求和。
```
total_cost = task_cost + collision_penalty
```
问题：planner会做trade-off——如果碰撞罚分小于不完成任务的罚分，它会选择**穿过障碍物**。

**COSMIK-MPPI（CaT）的做法**：碰撞不加到代价里，而是变成"存活概率"。
```
越接近障碍物 → 存活概率越低 → 这条轨迹的未来贡献都被衰减
```
没有trade-off，碰撞的轨迹直接被"杀死"。

### 7.2 怎么开启

编辑 `/workspace/storm/content/configs/mpc/franka_reacher.yml`，找到这两段：

```yaml
  cat_primitive_collision:
    enabled: false          # ← 改成 true
    ...

  cat_state_bound:
    enabled: false          # ← 改成 true
    ...
```

改完后**需要重启系统**（因为planner启动时读取配置）。

### 7.3 对应的代码

CaT的核心实现在 `storm/storm_kit/mpc/control/mppi.py`：

- **`_cat_build_delta()`**（约292行）：把碰撞违反量转换为终止风险δ
  - 对应论文公式(16)和(17)
  - `c_max` 用指数移动平均（EMA）自适应更新

- **`_exp_util()`**（约307行）：计算MPPI权重
  - 当CaT关闭：直接 `cost_to_go(costs)` → softmax → 权重
  - 当CaT开启：
    1. 从总代价中减去碰撞代价，得到纯任务代价 `task_costs`
    2. 构建 `delta`（终止风险），对应公式(16)
    3. 计算 `survival = cumprod(1 - delta)`，对应公式(18)
    4. 把任务代价转成正奖励 `r = b - task_costs`，对应公式(19)
    5. 最终代价 `cat_costs = -survival * r`，对应公式(21)
    6. 用 `cat_costs` 算 `cost_to_go` → softmax → 权重

### 7.4 CaT的关键参数

在 `franka_reacher.yml` 中：

| 参数 | 含义 | 默认值 |
|------|------|--------|
| `p_max` | 最大终止概率。越大，碰撞惩罚越强 | 0.01（primitive）, 0.1（state_bound） |
| `tau_c` | `c_max` 的EMA衰减系数。越接近1越平滑 | 0.95 |
| `tau_b` | baseline `b` 的EMA衰减系数 | 0.95 |
| `eps` | 数值稳定性的小常数 | 1e-6 |
| `distance_threshold` | 碰撞安全距离阈值（米） | 0.05 |

---

## 8. Demo速查卡

**明天demo的最小操作步骤**：

```bash
# ===== 0. 环境准备 =====
export DISPLAY=:1
xhost +local:
source /opt/ros/humble/setup.bash
source /workspace/ros2_ws/install/setup.bash

# ===== 1. 确认CaT已开启 =====
# 检查 /workspace/storm/content/configs/mpc/franka_reacher.yml
# cat_primitive_collision.enabled: true
# cat_state_bound.enabled: true

# ===== 2. 启动系统 =====
ros2 launch storm_pick_place_demo pick_place_sim_isaacsim.launch.py \
  armed:=true with_rviz:=true

# 等待终端输出: "storm_mppi_planner initialized"

# ===== 3. Kill task manager =====
pkill -9 -f "pick_place_task_manager"

# ===== 4. 发送目标 =====
# 老师给你坐标 (x, y, z)，替换下面的数字：
ros2 topic pub /goal_pose geometry_msgs/msg/PoseStamped "{
  header: {frame_id: 'fer_link0'},
  pose: {
    position: {x: 0.5, y: 0.2, z: 0.4},
    orientation: {x: 1.0, y: 0.0, z: 0.0, w: 0.0}
  }
}" --rate 10

# ===== 5. （可选）添加障碍物 =====
# 另开终端，发送障碍物：
ros2 topic pub /storm_pick_place/objects_markers \
  visualization_msgs/msg/MarkerArray "{
  markers: [{
    header: {frame_id: 'fer_link0'},
    ns: 'wall',
    id: 200,
    type: 1,
    action: 0,
    pose: {position: {x: 0.4, y: 0.0, z: 0.4}, orientation: {w: 1.0}},
    scale: {x: 0.05, y: 0.3, z: 0.3},
    color: {r: 1.0, g: 0.0, b: 0.0, a: 1.0}
  }]
}" --rate 5

# ===== 6. 关闭 =====
# Ctrl+C 停止所有pub，然后：
pkill -2 -f "ros2.launch"
```

### 常见问题

| 症状 | 原因 | 解决 |
|------|------|------|
| planner启动后立刻崩溃 | numpy版本不对 | 跑第2节的修复步骤 |
| 机器人来回乱动 | task manager在抢goal | `pkill -9 -f "pick_place_task_manager"` |
| 机器人穿过障碍物 | CaT没开（vanilla MPPI） | 改franka_reacher.yml开启CaT，重启 |
| RViz/Gazebo打不开 | X11没授权 | `export DISPLAY=:1 && xhost +local:` |
| 机器人不动 | armed=false 或 没发goal | 检查armed参数，确认goal在发送 |
| 目标到不了 | 超出工作空间 | x: 0.3~0.8, y: ±0.5, z: 0.1~0.8 |
