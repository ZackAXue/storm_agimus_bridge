# COSMIK-MPPI 深度教程

> 写给正在入门这个项目的你。每个理论概念都会指向代码中的具体实现。
> 目的：读完这份教程，你能理解从"给一个3D坐标"到"机器人安全到达"背后的每一层原理和代码。

---

## 目录

1. [MPPI理论基础](#1-mppi理论基础)
2. [代价函数详解](#2-代价函数详解)
3. [CaT：从Vanilla MPPI到COSMIK-MPPI](#3-cat从vanilla-mppi到cosmik-mppi)
4. [系统架构：从目标位姿到机器人运动](#4-系统架构从目标位姿到机器人运动)
5. [机器人模型与碰撞检测](#5-机器人模型与碰撞检测)
6. [配置参数速查](#6-配置参数速查)

---

## 1. MPPI理论基础

### 1.1 MPPI要解决什么问题？

你有一个7个关节的机械臂，想让它的末端（夹爪）从当前位置移动到目标位置。问题是：你不能直接说"夹爪往右移10cm"——你得告诉每个关节该怎么转。而且要避开障碍物、不超关节极限、动作要平滑。

传统方法（GB-MPC）是列方程然后解优化问题——计算梯度、二阶导数。这在碰撞约束多的时候特别慢（论文Table I，场景5下GB-MPC需要1812ms）。

MPPI的思路完全不同：**不求梯度，靠随机采样**。简单说就是：

> "我同时试1000种不同的关节运动方案，看哪些方案效果好，然后把好方案混合起来。"

### 1.2 核心循环：五步走

MPPI每20ms（50Hz）执行一次完整循环：

```
┌→ 1. 采样：从当前"最优猜测"附近随机生成1000条动作序列
│  2. 前向模拟：把这1000条序列在GPU上并行积分，得到1000条轨迹
│  3. 计算代价：评估每条轨迹的好坏（离目标多远、碰没碰障碍物等）
│  4. 加权平均：好轨迹权重大，坏轨迹权重小，加权求和更新"最优猜测"
│  5. 执行+滑窗：取第一步指令发给控制器，整个序列向前滚动一步
└──────────────────────────────────────────────────────────────────┘
```

### 1.3 第一步：采样

**论文公式(5)(6)**：MPPI维护一个高斯分布，表示"我目前觉得最好的动作序列"：

$$\pi_\mu = \prod_{t=0}^{T-1} \mathcal{N}(u_t; \mu_t, \Sigma_t)$$

每次迭代，从这个分布中采K=1000条动作序列。

**代码位置**：`storm/storm_kit/mpc/control/olgaussian_mpc.py`，`sample_actions()` 方法

这个方法做了什么：
- 从当前均值 `self.mean_action`（形状 [horizon, 7]）出发
- 加上按协方差缩放的随机噪声
- 支持多种采样策略：Halton序列（低差异采样，覆盖更均匀）、纯随机、knot-based（在关键点采样然后插值）
- 还会加入少量"零动作"样本（`null_act_frac`），确保"什么都不做"这个选项也被考虑
- 最终输出：`act_seq`，形状 [1000, 50, 7]——1000条序列，每条50步，每步7个关节的加速度

**配置**（`franka_reacher.yml`）：
```yaml
mppi:
  num_particles: 1000    # 采样数量K
  horizon: 50            # 预测步数T（50×0.02s = 1秒前瞻）
  init_cov: 0.05         # 初始协方差（控制采样范围）
  sample_params:
    type: 'multiple'     # 多种采样策略混合
    sample_ratio: {'halton': 0.0, 'halton-knot': 1.0, ...}
```

### 1.4 第二步：前向模拟（Rollout）

**论文公式(7)**：对每条采样的动作序列，从当前状态出发，逐步积分：

$$x_{t+1,k} = f_t(x_{t,k}, u_{t,k})$$

这里的"动力学模型"不是完整的动力学（那个太慢），而是简化的**二阶积分器**——控制量 $u$ 是关节加速度，积分得到速度和位置：

```
acceleration → (积分) → velocity → (积分) → position
```

**代码位置**：`storm/storm_kit/mpc/rollout/arm_base.py`，`rollout_fn()` 方法

这个方法做了什么：
1. 调用 `self.dynamics_model.tensor_step()`：把加速度积分成位置/速度序列
   - 积分器代码在 `storm/storm_kit/mpc/model/integration_utils.py`
2. 对每个时间步，用正运动学算出末端位姿和各连杆位姿
3. 调用 `cost_fn()` 计算代价
4. 返回包含代价、轨迹、碰撞信息的字典

**关键理解**：这1000条rollout是在GPU上**并行**计算的。每条rollout的形状是 [50, 21]（50步，每步21维状态=7位置+7速度+7加速度），1000条一起算就是一个 [1000, 50, 21] 的大tensor。这就是STORM用PyTorch+GPU加速的核心。

### 1.5 第三步：计算代价

**论文公式(8)(9)**：每条轨迹的总代价是各时间步代价的折扣求和：

$$L_k = \sum_{t=0}^{T-1} \gamma^t \ell_{t,k} + \gamma^T \ell_{T,k}$$

其中每步代价包括：

$$\ell_{t,k} = \ell_{ee} + \ell_x + \ell_u + \ell_{coll}$$

（目标位姿代价 + 状态正则 + 控制正则 + 碰撞代价）

代价的详细分解见[第2部分](#2-代价函数详解)。

**代码位置**：
- 各项代价的计算：`arm_reacher.py` 的 `cost_fn()` 方法
- 折扣求和 `cost_to_go()`：`mppi.py` 中的 `_exp_util()` 调用（约307行开始）

`cost_to_go` 做了什么：给每步的代价乘以折扣因子 $\gamma^t$（默认 $\gamma=0.98$），然后从后往前累加。这样越近的时间步权重越大，越远的越小。

### 1.6 第四步：加权平均

**论文公式(11)**：计算每条轨迹的权重——代价越低权重越大，用softmax实现：

$$\eta_k = \frac{\exp\left(-\frac{1}{\beta}(L_k - \min_i L_i)\right)}{\sum_j \exp\left(-\frac{1}{\beta}(L_j - \min_i L_i)\right)}$$

温度参数 $\beta$ 控制"挑剔程度"：
- $\beta$ 很小 → 几乎只选最好的那条轨迹（贪心）
- $\beta$ 很大 → 所有轨迹权重差不多（保守）
- 默认 $\beta = 0.7$

**代码位置**：`storm/storm_kit/mpc/control/mppi.py`，`_exp_util()` 方法

```python
# mppi.py 约440行
w = torch.softmax((-1.0/self.beta) * total_costs, dim=0)
```

就是这一行。`total_costs` 是每条轨迹的累计代价，softmax变成权重。

**论文公式(12)**：用权重更新控制序列均值：

$$\mu_t \leftarrow (1-\alpha_\mu)\mu_t + \alpha_\mu \sum_k \eta_k u_{t,k}$$

**代码位置**：`mppi.py`，`_update_distribution()` 方法

```python
# 加权求和得到新均值
weighted_seq = w.T * actions.T  # 权重 × 动作
new_mean = torch.sum(weighted_seq, dim=-1)
# 和旧均值混合
self.mean_action = (1 - step_size_mean) * self.mean_action + step_size_mean * new_mean
```

`step_size_mean`（默认0.98）控制更新速度。0.98意味着几乎完全采用新的加权结果。

### 1.7 第五步：执行和滑窗

只取更新后序列的**第一步**发给控制器，然后整个序列向前滚动一步：

```
更新前: [u0, u1, u2, ..., u49]
执行u0后滚动: [u1, u2, ..., u49, u_new]
```

最后一步 `u_new` 用零或随机值填充。

**代码位置**：`mppi.py`，`_shift()` 方法

这就是**receding horizon**（滑动窗口）的概念——永远在规划未来1秒的动作，但只执行第一步。下一个控制周期，重新从当前状态开始规划。

---

## 2. 代价函数详解

代价函数是MPPI的"评价标准"——它告诉planner什么是好的轨迹、什么是差的。

### 2.1 目标位姿代价 $\ell_{ee}$

**论文公式(2)**：

$$\ell_{ee}(x_t) = \| \log(T_{goal}^{-1} \cdot T_{ee}(q_t)) \|^2_{Q_{ee}}$$

直觉理解：测量当前末端位姿和目标位姿的差距。包括位置差（欧氏距离）和朝向差（旋转矩阵的差异）。

**代码位置**：`storm/storm_kit/mpc/cost/pose_cost.py`

这个文件实现了 `PoseCost` 类，`forward()` 方法：
- 输入：当前末端位置 `ee_pos` [1000, 50, 3]、旋转矩阵 `ee_rot` [1000, 50, 3, 3]
- 计算位置误差：`position_err = weight_pos * (ee_pos - goal_pos)`
- 计算朝向误差：`rotation_err = weight_rot * (I - R_goal^T @ R_current)`
- 合并为总代价

**配置**（`franka_reacher.yml`）：
```yaml
cost:
  goal_pose:
    vec_weight: [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]  # [rot×3, pos×3]的权重
    weight: [100.0, 200.0]                          # [朝向, 位置]的权重
    # 位置权重200 > 朝向权重100，意味着"到达正确位置"比"朝向正确"更重要
```

### 2.2 碰撞代价 $\ell_{coll}$

**论文公式(10)**：

$$\ell_{coll}(x_t) = \sum_r \max(d^{sgn}_r(x_t) + d_{th}, 0)$$

直觉理解：检查机器人每个连杆上的碰撞球和每个障碍物之间的距离。如果距离小于安全阈值 $d_{th}$，就产生碰撞代价。

**代码位置**：`storm/storm_kit/mpc/cost/primitive_collision_cost.py`

`PrimitiveCollisionCost` 类做了什么：
- 获取机器人各连杆上碰撞球的位置（来自forward kinematics）
- 计算每个碰撞球到每个障碍物的距离
- 如果距离 < `distance_threshold`，产生代价
- 代价和距离的差成正比——越近代价越大

碰撞球的定义在 `storm/content/configs/robot/franka.yml`——每个连杆上挂了若干个球，比如 `panda_hand` 上有18个球，`panda_link5` 上有12个球。

**配置**：
```yaml
cost:
  primitive_collision:
    weight: 1.0                # 碰撞代价权重
    distance_threshold: 0.05   # 安全距离阈值（5cm）
```

### 2.3 关节极限代价（State Bound）

防止关节角度或角速度超出物理极限。

**代码位置**：`storm/storm_kit/mpc/rollout/arm_base.py`，在 `cost_fn()` 中计算

使用smooth hinge loss：离极限越近代价越大，但过渡是平滑的。

**配置**：
```yaml
cost:
  state_bound:
    weight: 1000.0    # 很大！超关节极限是非常严重的事
    bound_thresh: 0.15
```

### 2.4 停止代价（Stop Cost）

鼓励机械臂在horizon末尾速度和加速度接近零。这样规划出的轨迹最终会"停下来"而不是飞出去。

**配置**：
```yaml
cost:
  stop_cost:
    weight: 5.0     # 速度→0
  stop_cost_acc:
    weight: 10.0    # 加速度→0
```

### 2.5 代价函数的整合

所有代价在 `arm_reacher.py` 的 `cost_fn()` 中加总：

```
total_cost = goal_pose_cost 
           + primitive_collision_cost 
           + state_bound_cost
           + stop_cost
           + stop_cost_acc
           + (可选) zero_vel_cost, zero_acc_cost, null_space_cost
```

每项都乘以各自的 `weight` 再求和。

---

## 3. CaT：从Vanilla MPPI到COSMIK-MPPI

> 这是整个项目最核心的创新。理解了CaT，就理解了COSMIK-MPPI。

### 3.1 Vanilla MPPI的避障有什么问题？

在Vanilla MPPI中，碰撞代价 $\ell_{coll}$ 和其他代价一起加总：

$$\ell_t = \ell_{ee} + \ell_x + \ell_u + \ell_{coll}$$

这意味着planner在做**trade-off**：

> "撞一下障碍物罚100分，但如果不撞就到不了目标（罚200分），那还是撞吧。"

这不是你想要的！碰撞应该是"绝对不行"，不是"罚分多一点"。

更麻烦的是调参：
- 碰撞权重太小 → 穿模
- 碰撞权重太大 → 数值不稳定，planner什么都不敢动
- 没有一个"刚好对"的值——因为它取决于当前的任务代价大小，而这会变化

### 3.2 CaT的核心思想

CaT（Constraints as Terminations）的思路：

> "碰撞不是罚分，而是'死亡'。轨迹越接近障碍物，它的未来就越'短'。"

具体来说：
1. **分离**：任务代价和碰撞约束分开处理，不加在一起
2. **终止概率**：碰撞违反量被转换为"这条轨迹在这一步死掉的概率"
3. **存活因子**：连续存活的概率是各步存活概率的乘积——越靠近障碍物越多次，存活概率越低
4. **衰减奖励**：轨迹的未来奖励被存活因子乘以衰减——"死掉"的轨迹贡献为零

### 3.3 数学推导（对着代码走一遍）

以下每一步都会标注**论文公式编号**和**代码位置**。

#### 第一步：分离任务代价和碰撞代价

**论文公式(13)(14)**：

$$\ell^{task}_{t,k} = \ell_{ee} + \ell_x + \ell_u$$
$$\ell^{task}_{T,k} = \ell_{ee} + \ell_x$$

注意：碰撞代价 $\ell_{coll}$ 不在里面了！

**代码**：`mppi.py` `_exp_util()` 约341行

```python
all_costs = trajectories["costs"]              # 总代价（包含碰撞）
task_costs = all_costs.clone()

# 减去碰撞代价，得到纯任务代价
if self._cat_pc_enabled:
    primitive_costs = trajectories["primitive_collision_costs"]
    task_costs = task_costs - primitive_costs   # ← 分离！

if self._cat_sb_enabled:
    state_bound_costs = trajectories["state_bound_costs"]
    task_costs = task_costs - state_bound_costs
```

这里的 `primitive_collision_costs` 和 `state_bound_costs` 是在 rollout 时单独记录的——`arm_base.py` 的 `rollout_fn()` 返回的字典包含这些拆分后的代价。

#### 第二步：碰撞违反量 → 终止风险

**论文公式(15)(16)(17)**：

碰撞违反量就是碰撞代价本身：$v^c_{t,k} = \ell_{coll}(x_{t,k})$

把违反量映射为终止风险（hazard）：

$$\delta^c_{t,k} = p^c_{max} \cdot \text{clip}\left(\frac{v^c_{t,k}}{c^c_{max}}, 0, 1\right)$$

其中 $c^c_{max}$ 是自适应的——用指数移动平均跟踪历史最大违反量：

$$c^c_{max} \leftarrow \tau^c_c \cdot c^c_{max} + (1-\tau^c_c) \cdot \max_{t,k} v^c_{t,k}$$

**为什么要自适应？** 如果用固定的归一化常数，你需要手动调它。用EMA让它自动适应当前碰撞的尺度。

**代码**：`mppi.py` `_cat_build_delta()` 约292行

```python
def _cat_build_delta(self, violation, *, ema_attr, tau_c, p_max, eps):
    eps_t = torch.as_tensor(eps, **self.tensor_args)
    batch_vmax = torch.clamp(torch.max(violation), min=eps_t)
    
    # EMA更新c_max（公式17）
    cmax_ema = getattr(self, ema_attr)
    if cmax_ema is None:
        cmax_ema = batch_vmax.detach().clone()
    else:
        cmax_ema = tau_c * cmax_ema + (1.0 - tau_c) * batch_vmax.detach()
    setattr(self, ema_attr, cmax_ema)
    
    # 归一化+clip（公式16）
    cmax = torch.maximum(torch.maximum(cmax_ema, batch_vmax), eps_t)
    delta = p_max * torch.clamp(violation / cmax, min=0.0, max=1.0)
    delta = torch.clamp(delta, min=0.0, max=p_max)
    return delta
```

输入：`violation` [1000, 50]（每条轨迹每个时间步的碰撞违反量）
输出：`delta` [1000, 50]（终止风险，范围 [0, p_max]）

#### 第三步：累积存活概率

**论文公式(18)**：

$$S_{t,k} = \prod_{m=0}^{t} (1 - \delta^c_{m,k})$$

直觉：每一步都有一定概率"死掉"（$\delta$），连续存活到第 $t$ 步的概率是各步存活概率的乘积。如果某条轨迹在第3步碰到了障碍物（$\delta$ 很大），那从第3步开始它的存活概率就急剧下降。

**代码**：`mppi.py` `_exp_util()` 约404行

```python
survival = torch.cumprod(1.0 - delta, dim=1)
```

就这一行。`cumprod` 是累积乘积，dim=1是沿时间步维度。

如果有多种约束（碰撞+关节极限），取逐元素最大的 $\delta$：

```python
delta = delta_list[0]
for delta_i in delta_list[1:]:
    delta = torch.maximum(delta, delta_i)  # 多种约束取最严格的
```

#### 第四步：代价转换为正奖励

**论文公式(19)(20)**：

$$r_{t,k} = b - \ell^{task}_{t,k}$$

为什么需要这一步？因为如果直接用 $S \times cost$，存活概率低会**减少**代价，反而让危险轨迹看起来更好——"反正它都'死'了，后面的代价都不用付了"。

所以把代价翻转成奖励（越好越大），然后乘以存活概率：存活概率低 → 获得的奖励少 → 最终"伪代价"高 → 被淘汰。

基线 $b$ 需要大于所有 task cost，用EMA跟踪：

$$b \leftarrow \max(\tau_b \cdot b + (1-\tau_b) \cdot \bar{b},\; \bar{b}) + \epsilon$$

**代码**：`mppi.py` `_exp_util()` 约406-424行

```python
# 计算自适应基线b（公式20）
batch_bmax = torch.max(task_costs)
if self._cat_pc_bmax_ema is None:
    self._cat_pc_bmax_ema = batch_bmax.detach().clone()
else:
    self._cat_pc_bmax_ema = (
        self._cat_pc_tau_b * self._cat_pc_bmax_ema
        + (1.0 - self._cat_pc_tau_b) * batch_bmax.detach()
    )
b = torch.maximum(self._cat_pc_bmax_ema, batch_bmax) + eps_shift

# 计算正奖励（公式19）
r_shift = b - task_costs    # 保证 >= 0
r_shift = torch.clamp(r_shift, min=0.0)
```

#### 第五步：最终伪代价

**论文公式(21)**：

$$L^{CaT}_k = -\sum_{t=0}^{T-1} \gamma^t S_{t,k} r_{t,k} - \gamma^T S_{T,k} r_{T,k}$$

负号是因为我们把奖励（大=好）变回代价（小=好）。存活概率 $S$ 乘以奖励 $r$：安全的轨迹得到完整奖励，危险的轨迹奖励被衰减。

**代码**：`mppi.py` `_exp_util()` 约426行

```python
cat_costs = -survival * r_shift                        # 伪代价
traj_costs = cost_to_go(cat_costs, self.gamma_seq)[:,0]  # 折扣累加
```

之后和普通MPPI一样，用softmax计算权重：

```python
w = torch.softmax((-1.0/self.beta) * total_costs, dim=0)
```

### 3.4 CaT vs Vanilla：代码对比

整个 `_exp_util()` 方法的逻辑分叉：

```python
def _exp_util(self, costs, actions, trajectories=None):
    if not any_cat_enabled:
        # === Vanilla MPPI ===
        traj_costs = cost_to_go(costs, self.gamma_seq)[:,0]
        # costs已经包含碰撞代价，直接算cost-to-go
    else:
        # === COSMIK-MPPI (CaT) ===
        # 1. 分离task_costs
        # 2. 构建delta → survival
        # 3. 计算shifted reward
        # 4. cat_costs = -survival * r_shift
        traj_costs = cost_to_go(cat_costs, self.gamma_seq)[:,0]
    
    # 两者都用softmax算权重
    w = torch.softmax((-1.0/self.beta) * traj_costs, dim=0)
    return w
```

**关键区别**：Vanilla直接对总代价（含碰撞罚项）做softmax；CaT把碰撞信息转化为存活概率来衰减奖励，不做加法trade-off。

### 3.5 CaT的参数

| 参数 | 含义 | 默认值 | 在哪里 |
|------|------|--------|--------|
| `enabled` | 是否开启CaT | false | `franka_reacher.yml` |
| `p_max` | 最大终止概率 | 0.01（碰撞）/ 0.1（关节极限） | 同上 |
| `tau_c` | c_max的EMA系数 | 0.95 | 同上 |
| `tau_b` | baseline b的EMA系数 | 0.95 | 同上 |
| `eps` | 数值稳定小常数 | 1e-6 | 同上 |

`p_max` 是最重要的调参旋钮：
- 太小 → 碰撞惩罚不够，可能还是会靠近障碍物
- 太大 → 太保守，机器人完全不敢动
- 论文用0.01对碰撞、0.1对关节极限

---

## 4. 系统架构：从目标位姿到机器人运动

### 4.1 整体数据流

```
  ┌──────────────┐
  │ 你 / RViz    │  发送 PoseStamped 到 /goal_pose
  └──────┬───────┘
         ↓
  ┌──────────────────────────────────────────┐
  │ STORM MPPI Planner (50Hz)                │
  │ storm_mppi_planner_node.py               │
  │                                          │
  │ 1. 接收goal_pose，做坐标变换             │
  │ 2. 接收sensor（当前关节状态）            │
  │ 3. 调用STORM的get_command()              │
  │    → MPPI采样+rollout+加权+更新          │
  │ 4. 用Pinocchio算前馈力矩τ_ff             │
  │ 5. 发布Control消息                       │
  │    {τ_ff, K=[Kp,Kd], q_des, dq_des}     │
  └──────┬───────────────────────────────────┘
         ↓ /control
  ┌──────────────────────────────────────────┐
  │ Linear Feedback Controller (~1000Hz)     │
  │ linear_feedback_controller.cpp           │
  │                                          │
  │ τ = K × (x_des - x_actual) + τ_ff      │
  │                                          │
  │ 以硬件速率跟踪MPPI给的参考轨迹           │
  └──────┬───────────────────────────────────┘
         ↓ 关节力矩
  ┌──────────────────────────────────────────┐
  │ Gazebo 仿真 / Franka 真实硬件            │
  └──────────────────────────────────────────┘
```

**为什么要两层控制？**
- MPPI在GPU上跑，每次需要约20ms，所以只能50Hz
- 但机器人需要~1000Hz的力矩指令才能稳定
- 解决方案：MPPI每20ms出一个"参考轨迹+增益"，LFC在两次MPPI更新之间以1000Hz插值跟踪

### 4.2 STORM ROS 2 桥接节点

**代码**：`ros2_ws/src/storm_agimus_bridge/storm_agimus_bridge/storm_mppi_planner_node.py`

这是连接ROS 2世界和STORM核心的桥梁。关键逻辑：

**初始化**（`_try_initialize` 方法）：
- 等待机器人URDF、初始关节状态、障碍物markers三者都收到
- 用Pinocchio加载机器人模型（用于计算前馈力矩）
- 创建STORM的ReacherTask（内部初始化MPPI控制器）
- 预计算坐标变换：ROS的TCP坐标系 ↔ STORM的ee_link坐标系

**主循环**（`_tick` 方法，50Hz）：
1. 从 `/sensor` 读取当前关节位置/速度
2. 从 `/goal_pose` 读取最新目标位姿
3. 做坐标变换：ROS frame → STORM frame
4. 调用 `self._task.get_command(t_step, state, control_dt)`
5. 用Pinocchio的RNEA算法计算前馈力矩：`τ_ff = pin.rnea(model, q_des, dq_des, ddq_des)`
6. 构建Control消息发布到 `/control`

**障碍物合并**（`_merge_markers_into_world` 方法）：
- 接收MarkerArray，转换成STORM能理解的碰撞体格式
- 跳过 `ignore_collision_namespaces` 里的命名空间（默认跳过 `pp_pick_object` 和 `pp_place_target`）
- 支持SPHERE和CUBE两种类型

### 4.3 Launch文件

**代码**：`ros2_ws/src/storm_pick_place_demo/launch/pick_place_sim_isaacsim.launch.py`

启动顺序：
1. 设置环境变量（`STORM_ROOT`、`PYTHONPATH`）
2. 启动 Franka 仿真栈（Gazebo + ros2_control + 控制器）
3. 启动 environment_publisher（环境URDF）
4. 等待关节状态非零（确认仿真已就绪）
5. 启动 object_manager、storm_mppi_planner、pick_place_task_manager

### 4.4 Control消息的结构

```
Control msg:
  header:        时间戳
  feedback_gain:  K矩阵 [7 × 14]，即 [Kp_diag, Kd_diag]
  feedforward:    τ_ff向量 [7]，前馈力矩
  initial_state:  Sensor msg，包含期望的 q_des, dq_des
```

LFC收到后执行：$\tau_i = Kp_i(q^{des}_i - q_i) + Kd_i(\dot{q}^{des}_i - \dot{q}_i) + \tau^{ff}_i$

---

## 5. 机器人模型与碰撞检测

### 5.1 Franka Panda模型

**代码**：`storm/storm_kit/differentiable_robot_model/differentiable_robot_model.py`

`DifferentiableRobotModel` 类做了什么：
- 从URDF加载Franka Panda的运动学链（7个旋转关节）
- URDF路径：`storm/content/assets/urdf/franka_description/franka_panda_no_gripper.urdf`
- 提供 `compute_forward_kinematics(q, qd, link_name)` 方法
  - 输入：关节角度q [batch, 7]、关节速度qd [batch, 7]
  - 输出：指定连杆的位置 [batch, 3] 和旋转矩阵 [batch, 3, 3]
- 提供 Jacobian 计算（用于某些代价函数）
- 所有计算都是**批量的**（同时算1000条轨迹）和**可微分的**（用PyTorch tensor）

状态表示：
- 位置：7维（7个关节角度）
- 速度：7维（7个关节角速度）
- 加速度：7维（MPPI的控制量）
- 完整状态：21维 + 1维时间 = 22维

### 5.2 碰撞表示

机器人和障碍物都被简化为几何原始体（primitives），因为精确碰撞检测太慢。

**机器人侧**——碰撞球：

定义在 `storm/content/configs/robot/franka.yml`：
```yaml
# 每个连杆上挂若干个球
panda_link5:
  - center: [0.0, 0.04, -0.15]
    radius: 0.06
  - center: [0.0, 0.04, -0.07]
    radius: 0.05
  # ...共12个球
panda_hand:
  # ...共18个球
```

用球来近似机械臂的形状。球越多越精确，但计算量越大。

**障碍物侧**——立方体和球：

定义在世界配置文件（如 `collision_primitives_3d.yml`）：
```yaml
world_model:
  coll_objs:
    cube:
      floor: {dims: [3,3,0.01], pose: [0,0,-0.05, 0,0,0,1]}
    sphere: {}
```

或者通过ROS 2的MarkerArray动态发送。

**人体侧**（COSMIK-MPPI论文中）：
- 用RT-COSMIK估计人体姿态
- 将人体简化为8个capsule（胶囊体）
- 通过MarkerArray发送给planner
- 这部分在当前代码库中不包含RT-COSMIK本身，但planner能接收和处理这些capsule

### 5.3 碰撞距离计算

**代码**：`storm/storm_kit/mpc/cost/primitive_collision_cost.py`

对每个(机器人碰撞球, 障碍物)对，计算距离：
- 球 vs 立方体：点到box表面的距离
- 球 vs 球：中心距离 - 两球半径

如果距离 < `distance_threshold`（默认5cm），产生碰撞代价。

论文中提到一共24个碰撞对（11个机器人capsule × obstacles + self-collision pairs）。

### 5.4 障碍物动态合并

**代码**：`storm_mppi_planner_node.py` 的 `_merge_markers_into_world()` 方法

当收到新的MarkerArray时：
1. 遍历每个marker
2. 跳过 `ignore_collision_namespaces` 中的（如 `pp_pick_object`）
3. SPHERE类型：记录中心位置和半径
4. CUBE类型：记录位置、朝向和尺寸
5. 更新STORM内部的世界模型
6. 下一次MPPI rollout就会使用新的障碍物进行碰撞检测

---

## 6. 配置参数速查

### 6.1 MPPI核心参数

文件：`storm/content/configs/mpc/franka_reacher.yml`

| 参数 | 默认值 | 含义 | 调参建议 |
|------|--------|------|----------|
| `horizon` | 50 | 预测步数（×0.02s=1秒前瞻） | 越大规划越远，但越慢 |
| `num_particles` | 1000 | 采样轨迹数 | 越大探索越充分，但越慢 |
| `beta` | 0.7 | 温度参数 | 小=贪心（容易局部最优），大=保守 |
| `gamma` | 0.98 | 折扣因子 | 接近1=远处代价也重要 |
| `init_cov` | 0.05 | 初始采样协方差 | 大=探索范围大 |
| `step_size_mean` | 0.98 | 均值更新步长α | 接近1=更新快 |
| `n_iters` | 1 | 每个控制周期的优化迭代次数 | 通常1就够（实时约束） |
| `control_dt` | 0.02 | 控制周期（秒） | 50Hz |
| `control_space` | 'acc' | 控制量类型 | 加速度控制 |

### 6.2 CaT参数

文件：`storm/content/configs/mpc/franka_reacher.yml`

| 参数 | 范围 | 默认值 | 含义 |
|------|------|--------|------|
| `cat_primitive_collision.enabled` | bool | false | 是否对碰撞开启CaT |
| `cat_primitive_collision.p_max` | (0, 1] | 0.01 | 最大终止概率 |
| `cat_primitive_collision.tau_c` | [0, 1) | 0.95 | c_max的EMA系数 |
| `cat_primitive_collision.tau_b` | [0, 1) | 0.95 | baseline的EMA系数 |
| `cat_state_bound.enabled` | bool | false | 是否对关节极限开启CaT |
| `cat_state_bound.p_max` | (0, 1] | 0.1 | 最大终止概率 |

### 6.3 代价权重

文件：`storm/content/configs/mpc/franka_reacher.yml`

| 代价项 | 权重 | 说明 |
|--------|------|------|
| `goal_pose.weight` | [100, 200] | [朝向, 位置] |
| `primitive_collision.weight` | 1.0 | 碰撞代价（开CaT时可设0） |
| `state_bound.weight` | 1000.0 | 关节极限（非常重要） |
| `stop_cost.weight` | 5.0 | 速度→0 |
| `stop_cost_acc.weight` | 10.0 | 加速度→0 |
| `zero_vel_cost.weight` | 0.0 | 关闭 |
| `null_space_cost.weight` | 0.0 | 关闭 |

### 6.4 ROS桥接参数

文件：`ros2_ws/src/storm_agimus_bridge/config/storm_mppi_planner_params.yaml`

| 参数 | 默认值 | 含义 |
|------|--------|------|
| `goal_topic` | /goal_pose | 目标位姿topic |
| `rate_hz` | 50.0 | planner频率 |
| `kp` | [60.0] | 反馈增益Kp（对角，所有关节相同） |
| `kd` | [5.0] | 反馈增益Kd |
| `feedforward_mode` | inverse_dynamics | 前馈力矩计算方式 |
| `storm_task_file` | franka_reacher.yml | MPPI配置文件 |
| `storm_world` | collision_table.yml | 世界障碍物配置 |
| `mppi_device` | cuda:0 | GPU设备 |
| `ignore_collision_namespaces` | [pp_pick_object, pp_place_target] | 忽略的碰撞命名空间 |

### 6.5 LFC参数

文件：`ros2_ws/src/storm_pick_place_demo/config/linear_feedback_controller_params.yaml`

| 参数 | 含义 |
|------|------|
| `moving_joint_names` | 控制的关节列表（fer_joint1~7） |
| `fer_jointN: {p, d}` | 每个关节的PD增益（启动时用） |
| `remove_gravity_compensation_effort` | true（Franka自带重力补偿） |
| `pd_to_lf_transition_duration` | 0.1s（从PD切换到LFC的过渡时间） |

---

## 附录：文件导航地图

```
/workspace/storm/                          ← STORM核心库
├── storm_kit/mpc/
│   ├── control/
│   │   ├── mppi.py                        ★ MPPI算法+CaT实现
│   │   ├── olgaussian_mpc.py              ★ 采样+分布更新
│   │   └── control_base.py                  优化循环基类
│   ├── rollout/
│   │   ├── arm_reacher.py                 ★ Reacher任务的代价函数
│   │   └── arm_base.py                    ★ Rollout+代价计算基类
│   ├── cost/
│   │   ├── pose_cost.py                   ★ 目标位姿代价
│   │   └── primitive_collision_cost.py    ★ 碰撞代价
│   ├── task/
│   │   ├── reacher_task.py                  ReacherTask入口
│   │   └── arm_task.py                      初始化MPPI控制器
│   └── model/
│       └── integration_utils.py             加速度→速度→位置积分
├── storm_kit/differentiable_robot_model/
│   └── differentiable_robot_model.py      ★ 正运动学+Jacobian
├── content/configs/
│   ├── mpc/franka_reacher.yml             ★ MPPI+代价+CaT配置
│   ├── gym/collision_primitives_3d.yml    ★ 世界障碍物
│   └── robot/franka.yml                     碰撞球定义
└── scripts/
    └── validate_shifted_cat_...py           CaT验证脚本

/workspace/ros2_ws/src/
├── storm_agimus_bridge/
│   ├── storm_mppi_planner_node.py         ★ ROS2↔STORM桥接
│   └── config/storm_mppi_planner_params.yaml
├── storm_pick_place_demo/
│   ├── pick_place_task_manager_node.py      任务编排（pick&place）
│   ├── launch/pick_place_sim_isaacsim.launch.py  ★ 启动文件
│   └── config/linear_feedback_controller_params.yaml
└── linear-feedback-controller/
    └── src/linear_feedback_controller.cpp   底层力矩控制
```

标★的是你最需要熟悉的文件。
