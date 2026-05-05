# How MPPI Works in STORM (Cosmik-MPPI)

This doc explains, end-to-end and with formulas, how Model Predictive Path
Integral (MPPI) control is implemented in this repo, anchored to:

- Code: `storm/storm_kit/mpc/control/mppi.py`,
  `storm/storm_kit/mpc/control/olgaussian_mpc.py`,
  `storm/storm_kit/mpc/control/control_utils.py`.
- Config: `storm/content/configs/mpc/franka_reacher.yml` — the `mppi:` block
  used by every demo launched through `pick_place_sim_isaacsim.launch.py` /
  `pick_place_real.launch.py`.
- Implementation paper: *Information Theoretic MPC for Model-Based
  Reinforcement Learning* (Williams et al., 2017), with STORM-specific
  modifications (covariance update, knot-point sampling, shifted Constraint-
  as-Terminal hazards).

If you want to read the paper alongside the code, the most important
deviation is that STORM **does not include the standard control cost
`β · uᵀΣ⁻¹u` term** by default (`alpha = 1` in the YAML disables it; see
`MPPI._control_costs`, `mppi.py:444`). Cost shaping is done entirely through
the `cost:` block in `franka_reacher.yml`.

---

## 1. The MPC loop at a glance

At every control tick (`control_dt = 0.02 s` → 50 Hz):

```
shift mean & cov forward by one step      # warm-start across ticks
for n in 1 .. n_iters:                    # n_iters = 1 in YAML
    sample N action sequences U_k         # num_particles = 1000
    rollout dynamics, compute per-step cost c_t(x_t, u_t)
    compute discounted cost-to-go C(τ_k)
    weight each particle:  w_k ∝ exp(-C(τ_k) / β)
    update μ ← (1 - α_μ)·μ + α_μ · Σ_k w_k · U_k
    update Σ ← (1 - α_Σ)·Σ + α_Σ · weighted_cov(U_k - μ)
emit u_0 = μ_0   (sample_mode = 'mean')
```

Symbols used throughout:

| Symbol | Meaning | YAML key |
|--------|---------|----------|
| `H`   | planning horizon (steps)              | `horizon: 50` |
| `N`   | number of rollouts per tick           | `num_particles: 1000` |
| `A`   | action dimension (= 7 for Franka, control_space=`acc`) | – |
| `μ ∈ ℝ^{H×A}` | mean action sequence (the plan) | – |
| `Σ`   | sampling covariance (shape depends on `cov_type`) | `cov_type` |
| `β`   | softmax temperature                    | `beta: 0.7` |
| `γ`   | per-step discount factor               | `gamma: 0.90` |
| `α_μ` | mean step size                         | `step_size_mean: 0.98` |
| `α_Σ` | covariance step size                   | `step_size_cov: 0.7` |
| `κ`   | covariance inflation per shift         | `kappa: 0.005` |

---

## 2. Initial distribution: `init_cov`, `init_mean`

When the controller is reset (`OLGaussianMPC.reset_distribution`, `olgaussian_mpc.py:295`):

- `mean_action ← init_mean`. STORM passes `init_mean = zeros(H, A)` from the
  task wrapper, so the planner starts with a "do nothing" plan.
- `cov_action` is built from the scalar `init_cov` according to `cov_type`:

| `cov_type`     | Resulting Σ |
|----------------|-------------|
| `sigma_I`      | scalar `init_cov`, broadcast to `init_cov · I_A` |
| `diag_AxA`     | diagonal vector, all entries `init_cov` (size `A`) |
| `full_AxA`     | `init_cov · I_A` (full A×A matrix, used in YAML) |
| `full_HAxHA`   | `init_cov · I_{HA}` (full block, decorrelates time) |

In `franka_reacher.yml` we use `cov_type: full_AxA` with `init_cov: 0.005`,
i.e.

```
Σ_0 = 0.005 · I_7        (acceleration, units (m/s²)² · rad²/s⁴ mixed)
```

`init_cov` is a **per-action-dimension variance**, not a stddev. The initial
sampling stddev along each axis is therefore √0.005 ≈ 0.071 (in
acceleration units). It is intentionally small in this repo because we run
`hotstart: True`: after the first solve, the warm-started μ is already a
good plan, and we don't want to inject huge noise that would smash it.

> ⚠️ If you increase `init_cov`, also reconsider `kappa` (Section 7) and
> `step_size_cov` — large initial variance combined with `update_cov: True`
> can let Σ collapse very fast on the first iteration.

---

## 3. Sampling N action sequences

`OLGaussianMPC.sample_actions` (`olgaussian_mpc.py:166`) draws

```
ε_k  ~  N(0, I)                  (k = 1 .. N - 2 - num_null - num_neg)
U_k  =  μ  +  ε_k · Lᵀ              where  L · Lᵀ = Σ
```

`L` is `full_scale_tril`, the Cholesky factor of Σ (`scale_tril` is updated
in `_shift`, `mppi.py:248`). For `cov_type: full_AxA`, `L` is `A × A` and
the same factor is applied at every horizon step, so noise across time is
**independent per step** but correlated across action dimensions.

### Knot-point sampling

`sample_params:` controls *how* the εs are drawn. In the YAML:

```yaml
sample_params:
  type: 'multiple'
  fixed_samples: True
  sample_ratio: {'halton':0.0, 'halton-knot':1.0, 'random':0.0, 'random-knot':0.0}
  knot_scale: 4
```

`halton-knot` means: do not sample at all `H = 50` steps independently; sample
at `H / knot_scale = 12` knots (Halton low-discrepancy sequence) and
B-spline-interpolate to `H = 50`. This produces **smooth** noisy action
sequences, which is critical when `control_space: 'acc'` — random IID noise
in acceleration would integrate to extremely jerky velocities.

`fixed_samples: True` means the *ε pattern* is regenerated deterministically
from a seed each tick (good for reproducibility, dataset collection, and
A/B comparisons of cost terms). The covariance `L` still rescales them, so
the effective distribution is correct.

### Special particles appended after sampling

`num_particles = 1000` is split as:

```
num_null_particles  = round(null_act_frac · N)        = 10
num_neg_particles   = 0   (= round(null_act_frac·N) - num_null)
num_nonzero         = N - num_null - num_neg          = 990
```

with `null_act_frac: 0.01`. After noise sampling we also append:

- **Zero-noise** sequence (just μ itself) — guaranteed to be in the batch.
- **Best trajectory** from the previous tick — gives MPPI persistence.
- 10 **null sequences** (all zeros) — useful for "stop in place" being
  always evaluated by the cost.

So there are always 1000 trajectories rolled out, but they aren't all
i.i.d. Gaussian samples around μ.

---

## 4. Rollouts and per-step cost

For each `U_k`, `_rollout_fn(state, U_k)` integrates the model dynamics for
`H` steps and returns a `costs` tensor of shape `[N, H]` plus, when
shifted-CaT is enabled, separate `primitive_collision_costs` /
`primitive_collision_violation` tensors.

The per-step cost is the **sum of every cost term** in the YAML `cost:`
block — `goal_pose`, `ee_vel`, `stop_cost`, `state_bound`,
`primitive_collision`, etc. Each term has its own `weight` and Gaussian
shaping `gaussian_params`. The MPPI parameters in this doc are agnostic to
*which* cost terms are active; they only see the scalar sum.

---

## 5. Discounted cost-to-go: `gamma`

`gamma_seq` (in `Controller.__init__`, `control_base.py:94`) is

```
gamma_seq = [1, γ, γ², …, γ^{H-1}]      shape (1, H)
```

`cost_to_go` (`control_utils.py:372`) computes the **discounted suffix sum**:

```
C_t(τ_k) = Σ_{s = t}^{H - 1}  γ^{s - t} · c_s(x_s, u_s)
```

then takes `[:, 0]` to get the total trajectory cost `C(τ_k) = C_0(τ_k)`.

With `gamma: 0.90` and `H: 50`, the effective look-ahead is roughly
`1 / (1 - γ) = 10` steps = 0.20 s of dominant influence — costs further out
are still counted but at exponentially shrinking weight (`0.9⁵⁰ ≈ 0.005`).

Lower `γ` ⇒ greedier, more reactive (good for dynamic obstacles, bad for
long-horizon goal alignment). Higher `γ` ⇒ patient, plans further ahead.

---

## 6. Softmax weighting: `beta`

The information-theoretic update assigns each rollout a weight (`_exp_util`,
`mppi.py:307`):

```
w_k = softmax(-C(τ_k) / β)_k
    = exp(-C(τ_k) / β)  /  Σ_j exp(-C(τ_j) / β)
```

`β = 0.7` is the **temperature** of the soft-min over costs.

Interpretation: this is the closed-form Bayesian posterior over actions
when you treat `exp(-C/β)` as a likelihood under a "low-cost is more
likely" model. It is also the Boltzmann distribution at temperature `β`.

| β regime | Behavior |
|----------|----------|
| `β → 0`  | Argmin: only the lowest-cost rollout matters (greedy, brittle, high variance update). |
| `β → ∞`  | Uniform: every rollout weighted equally (no learning signal). |
| `β ≈ 0.5–2.0` | Useful range; needs to be matched to the **scale of your costs**. |

**Critical**: `β` is not unit-free. If you 10× your cost weights in
`franka_reacher.yml`, you should ~10× `β` to keep the same effective
softness. If after a cost-weight change the planner gets jittery, look at
`β` first.

---

## 7. Mean update: `step_size_mean`

The "raw" maximum-entropy update from the weights gives a new candidate
mean (`_update_distribution`, `mppi.py:140`):

```
μ̃   =  Σ_k  w_k · U_k                 (Eq. 5; mppi.py:166-170)
```

i.e. the weighted average of all sampled action sequences. STORM then
**EMA-blends** this candidate with the previous mean:

```
μ  ←  (1 - α_μ) · μ  +  α_μ · μ̃        (mppi.py:185)
```

with `α_μ = step_size_mean = 0.98`.

So we are *almost entirely* trusting the new soft-min update each tick;
only 2 % of the previous mean carries over. This is reasonable because

1. We already warm-start the mean across ticks via `_shift`, so "the
   previous mean" is the previous tick's *plan*, not a stale solution to
   the same problem.
2. `n_iters: 1` — only one MPPI iteration per control tick. With
   `n_iters > 1`, lower `step_size_mean` matters more.

| `step_size_mean` | Effect |
|------------------|--------|
| `1.0` | Pure replacement: `μ ← μ̃`. Maximally responsive, no smoothing across `n_iters`. |
| `0.5` | Half-and-half (typical paper default for n_iters > 1). |
| `0.0` | Mean is frozen — debug only. |

---

## 8. Covariance update: `step_size_cov`, `update_cov`, `cov_type`

When `update_cov: True`, MPPI re-fits Σ to the **distribution of *good*
sampled deltas** δ_k = U_k − μ, weighted by w_k.

For `cov_type: full_AxA` (`mppi.py:210`):

```
weighted_delta  =  √w_k · δ_k                (per-particle, per-step)
Σ̃              =  (1 / H) · Σ_{k,t} weighted_delta_{k,t} · weighted_delta_{k,t}ᵀ
Σ               ←  (1 - α_Σ) · Σ  +  α_Σ · Σ̃
```

with `α_Σ = step_size_cov = 0.7`.

The intuition: rollouts that achieved low cost get weight `w_k ≈ 1`, so
their action perturbations contribute fully to the new covariance.
Rollouts that were far off get `w_k ≈ 0` and contribute nothing. The
update therefore **shrinks Σ in directions that didn't help and keeps it
in directions that did**, automatically narrowing the search distribution
as the planner converges.

| `cov_type`   | What gets fit |
|--------------|---------------|
| `diag_AxA`   | Per-action-dim variances only (no cross-coupling). |
| `full_AxA`   | Full A×A matrix (used here): captures correlations across joint accelerations. |
| `full_HAxHA` | Full HA×HA: captures across time too — much higher dim, can overfit, rarely used. |

If you set `update_cov: False`, Σ stays at `init_cov · I` forever (apart
from the `kappa` inflation). That's a useful debug step when tuning costs.

---

## 9. Warm-start / shift: `hotstart`, `base_action`, `kappa`

`hotstart: True` means we don't reset μ/Σ at the start of every control
tick. Instead, `_shift(1)` (`olgaussian_mpc.py:231`, `mppi.py:240`) does:

1. **Roll the mean forward**:
   ```
   μ[0:H-1] ← μ_old[1:H]        (drop the action we just executed)
   μ[H-1]   ← <new last step>     per `base_action`
   ```
   With `base_action: 'repeat'`, the new last step copies `μ[H-2]`. Other
   options: `'null'` (zero), `'random'` (Gaussian noise).

2. **Inflate Σ** to re-introduce exploration that was destroyed by the
   covariance shrinkage in step 8:
   ```
   Σ ← Σ + κ · I            (cov_type = full_AxA)
   L ← cholesky(Σ)
   ```
   with `κ = kappa = 0.005`.

`κ` is the **single most important "exploration recovery" knob**. Without
it, `Σ` collapses to ~zero after a few ticks (because `step_size_cov` is
high) and the planner can no longer escape a local min. `init_cov + κ`
roughly sets the steady-state stddev² in directions that aren't actively
useful.

Rule of thumb: keep `κ ≲ init_cov`. In this YAML, `κ = init_cov = 0.005`
(coincidentally equal); both are floors on Σ.

---

## 10. Action emission: `sample_mode`, `squash_fn`

After updating μ, the controller emits *one* action sequence to the
downstream linear-feedback controller:

```python
# olgaussian_mpc.py:144
if sample_mode == 'mean':
    act_seq = clamp(μ, action_lows, action_highs)     # squash_fn = 'clamp'
elif sample_mode == 'sample':
    act_seq = clamp(μ + ε · Lᵀ, …)                    # noisy emission
```

In this repo, `sample_mode: 'mean'` and `squash_fn: 'clamp'` — emit the
deterministic plan, hard-clip at action box (`max_acc: 5.0` for the Franka
acceleration interface).

The downstream `linear_feedback_controller` then converts this into
torques via gain matrices computed on the GPU at MPPI rate; STORM doesn't
emit torques itself.

---

## 11. Particle decomposition: `null_act_frac`

We already saw this in Section 3 but it deserves a parameter entry:

```
num_null = round(null_act_frac · N)          # all-zero action seqs
num_neg  = round(null_act_frac · N) - num_null
num_nonzero = N - num_null - num_neg
```

With `null_act_frac: 0.01` and `N = 1000`: 10 null particles, 0 negative,
988 noisy (plus +best+zero-noise). The null particles ensure that "stay
still" is always one of the evaluated options — useful when the dynamics
push the robot away from a good state and you want the cost-of-staying as
a baseline.

Setting `null_act_frac > 0` slightly higher is a cheap safety
intervention near goals (it makes "stop" more likely if no rollout
strongly improves on it).

---

## 12. Constraint-as-Terminal hazards: `cat_primitive_collision`

This block is a **STORM-cosmik addition** (not in the original Williams
paper). It makes collisions act as a **probabilistic kill** rather than a
soft cost, by reshaping `_exp_util`.

When `cat_primitive_collision.enabled: true` (it is in the YAML),
`_exp_util` (`mppi.py:307`) does:

1. Subtract the primitive-collision cost from the total cost so it isn't
   double-counted: `task_costs = total_costs - primitive_collision_costs`.

2. Build a per-step **hazard rate** δ_t from the violation magnitude:

   ```
   c_max ← max(τ_c · c_max_ema + (1 - τ_c) · batch_max,  batch_max,  ε)
   δ_t   = p_max · clip(violation_t / c_max,  0,  1)        ∈ [0, p_max]
   ```

   `c_max_ema` is an exponential moving average of the worst-violation
   seen recently (`tau_c: 0.90`). Normalising by it makes δ_t
   **scale-free** w.r.t. the absolute size of the SDF distance — it only
   cares how bad *this* rollout is relative to the recent worst.

3. Convert hazard to **survival probability** along the horizon:

   ```
   S_t = ∏_{s ≤ t} (1 - δ_s)                # cumulative survival
   ```

4. Build a shifted (non-negative) reward and combine:

   ```
   r̂_t          = (b - task_costs)_t,   with b ≥ max(task_costs)
   cat_costs_t  = - S_t · r̂_t
   C(τ_k)       = cost_to_go(cat_costs, gamma_seq)[:, 0]
   ```

5. Feed `C(τ_k)` into the standard softmax weighting:
   `w_k = softmax(-C/β)`.

The effect: a rollout that came close to a collision early loses most of
its future reward (because `S_t → 0`), even if the rest of the trajectory
looks good. This kills risky plans far more aggressively than a soft cost.

| YAML key | Meaning |
|----------|---------|
| `p_max: 0.07`         | Hazard at the *worst* observed violation. With `0.07`, after 10 steps at full hazard `S = 0.93¹⁰ ≈ 0.48` — a "kill rate" of ~50 % over a sustained worst-case violation. |
| `tau_c: 0.90`         | EMA on `c_max` (smoothing of normalisation scale). Lower → more reactive; higher → more stable. |
| `tau_b: 0.90`         | EMA on the reward-shift baseline `b`. |
| `eps: 1e-6`           | Numerical floor to avoid `0/0`. |
| `distance_threshold: 0.025` | Collision SDF margin (m) below which violation is non-zero. |
| `violation_clip_max: 0.2`   | Hard upper-bound on raw violation before normalisation. |
| `violation_scale: 0.25`     | Multiplier on the raw violation. |

> 🔧 **Tuning recipe** (from feedback memory): if MPPI hesitates near
> obstacle-adjacent goals, **lower `p_max` first** — the hazard is killing
> rollouts that reach toward the goal too aggressively. `0.01` was the
> previous default; we run `0.07` here to make it bite harder near the
> shelf.

`cat_state_bound:` is the analogous mechanism for joint-limit violations
and is `enabled: false` in this YAML.

---

## 13. Algorithm pseudocode (full pipeline used per tick)

```
# pre: μ, Σ, L = chol(Σ), best_traj from previous tick

_shift(1):
    μ        ← roll(μ, -1);     μ[H-1] ← μ[H-2]    (base_action = 'repeat')
    best     ← roll(best, -1)
    Σ        ← Σ + κ·I
    L        ← chol(Σ)

for n in 1 .. n_iters:                                    # n_iters = 1

    # === sample (Section 3) ===
    ε_k      ~  knot-Halton (H_knot = H/4 → spline → H, A)
    U_k      =  μ  +  ε_k · Lᵀ
    U        =  [ U_1 … U_{N-2-num_null}  ,  best ,  μ_zero ,  null_seqs ]

    # === rollout (Section 4) ===
    {x_t}, c_t = dynamics_rollout(state, U)

    # === weighted cost (Section 5–6, 12) ===
    if any cat enabled:
        δ_t   = p_max · clip(viol_t / c_max, 0, 1)
        S_t   = ∏_{s≤t}(1 - δ_s)
        C_k   = cost_to_go(- S_t · (b - task_costs_t),  γ_seq)[0]
    else:
        C_k   = cost_to_go(c_t, γ_seq)[0]

    w_k       = softmax(- C_k / β)

    # === update mean (Section 7) ===
    μ̃        = Σ_k w_k · U_k
    μ         = (1 - α_μ)·μ + α_μ·μ̃

    # === update cov (Section 8) ===
    if update_cov:
        δ_k   = U_k - μ
        Σ̃    = (1/H) · Σ_{k,t} (√w_k · δ_{k,t})(√w_k · δ_{k,t})ᵀ
        Σ     = (1 - α_Σ)·Σ + α_Σ·Σ̃
        # L is rebuilt at next _shift, after the κ·I inflation

    best_traj = U[argmax_k w_k]

# === emit (Section 10) ===
emit  u_0 = clamp(μ_0, action_lows, action_highs)
```

---

## 14. Parameter quick-reference

Pulled directly from the `mppi:` block of
`storm/content/configs/mpc/franka_reacher.yml`:

| Key | Value | Section | What it does |
|-----|-------|---------|---------------|
| `horizon`        | `50`        | 1   | Lookahead steps (`50 · 0.02 s = 1.0 s`). |
| `init_cov`       | `0.005`     | 2   | Initial per-axis variance of action noise. |
| `gamma`          | `0.90`      | 5   | Cost-to-go discount; effective lookahead `≈ 1/(1-γ)` steps. |
| `n_iters`        | `1`         | 1,7 | MPPI inner iterations per control tick. |
| `step_size_mean` | `0.98`      | 7   | EMA weight on the new mean update. |
| `step_size_cov`  | `0.7`       | 8   | EMA weight on the new covariance update. |
| `beta`           | `0.7`       | 6   | Softmax temperature; **must match cost scale**. |
| `alpha`          | `1`         | (0) | `1` ⇒ disable control cost term `(1/2)μᵀΣ⁻¹μ`. |
| `num_particles`  | `1000`      | 3,11| Rollouts per tick (cost ≈ linear). |
| `update_cov`     | `True`      | 8   | Re-fit Σ each tick from weighted samples. |
| `cov_type`       | `full_AxA`  | 2,8 | A×A full-rank cov; couples joint axes, not time. |
| `kappa`          | `0.005`     | 9   | Cov inflation per shift; floor on stddev². |
| `null_act_frac`  | `0.01`      | 11  | Fraction of "stop" particles in batch. |
| `sample_mode`    | `'mean'`    | 10  | Emit deterministic μ_0, not a sample. |
| `base_action`    | `'repeat'`  | 9   | New last horizon step on shift (copy prev). |
| `squash_fn`      | `'clamp'`   | 10  | Action clipping at `action_lows/highs`. |
| `hotstart`       | `True`      | 9   | Carry μ/Σ across control ticks. |
| `visual_traj`    | `'ee_pos_seq'` | – | Which trajectory tensor to publish for RViz. |
| `sample_params.type` | `'multiple'` | 3 | Use the `MultipleSampleLib` (mixes Halton/random/knot). |
| `sample_params.sample_ratio.halton-knot` | `1.0` | 3 | All samples are Halton at knots → spline. |
| `sample_params.knot_scale` | `4` | 3 | `H_knots = H / 4 = 12` knots. |
| `cat_primitive_collision.p_max` | `0.07` | 12 | Per-step kill probability at worst violation. |
| `cat_primitive_collision.tau_c` | `0.90` | 12 | EMA on the violation normalisation scale. |
| `cat_primitive_collision.tau_b` | `0.90` | 12 | EMA on the shifted-reward baseline. |
| `cat_primitive_collision.distance_threshold` | `0.025` | 12 | SDF margin (m) for "in collision". |

---

## 15. Tuning checklist

When the planner misbehaves, change parameters in this order:

1. **Costs first.** Almost every "MPPI is wrong" symptom is actually a
   cost-shaping problem. Plot the per-cost contributions before touching
   MPPI knobs.
2. **`beta`.** If costs were rescaled, `beta` likely needs to track. Symptom
   of mistuned `β`: weights are either uniform (`β` too high) or all on one
   particle (`β` too low). Check `top_values` in `_update_distribution`.
3. **`cat_primitive_collision.p_max`.** Hesitation near obstacles → lower
   `p_max`. Wall-collisions → raise `p_max`.
4. **`kappa` and `init_cov`.** If the planner gets stuck and never
   recovers, Σ has collapsed — raise `kappa` (and `init_cov` if it gets
   stuck on the first solve).
5. **`num_particles`.** More is better up to GPU saturation; usually 1000
   is plenty for a 7-DOF arm.
6. **`horizon`.** Long horizons are expensive AND make the cost-to-go
   harder to satisfy. Don't go past ~50 unless you have a reason.
7. **`step_size_mean` / `step_size_cov`.** Touch last. With `n_iters: 1`
   you almost never need these to be < 0.7.

---

## 16. Pointers into the code

| What | Where |
|------|-------|
| MPPI class                          | `storm/storm_kit/mpc/control/mppi.py` |
| `_update_distribution` (Sec. 7–8)   | `mppi.py:140` |
| `_exp_util` (Sec. 6, 12)            | `mppi.py:307` |
| `_shift` + κ inflation (Sec. 9)     | `mppi.py:240` |
| `OLGaussianMPC.sample_actions` (Sec. 3) | `olgaussian_mpc.py:166` |
| `reset_distribution` (Sec. 2)       | `olgaussian_mpc.py:295` |
| `cost_to_go` (Sec. 5)               | `control_utils.py:372` |
| `gamma_seq` build                   | `control_base.py:94` |
| Knot-point sample lib               | `storm/storm_kit/mpc/control/sample_libs.py` |
| Cost terms (`goal_pose`, etc.)      | `storm/storm_kit/mpc/cost/` |

---

## Appendix A — Why STORM disables the `β·uᵀΣ⁻¹u` control cost (`alpha = 1`)

Williams et al.'s information-theoretic derivation gives the optimal
update as

```
μ_new(t) = μ(t)  +  Σ_k w_k · ε_k(t)        [paper Eq. 3]
w_k      ∝ exp( -(1/β) · ( S(τ_k) + γ · Σ_t  μ(t)ᵀ Σ⁻¹ ε_k(t) ) )
```

i.e. there's an extra `μᵀΣ⁻¹ε` cross-term per particle (the "control
cost"). STORM's `_control_costs` (`mppi.py:444`) implements this term, but
it's gated on `alpha`:

```python
if self.alpha == 1:
    return zeros(...)        # disabled
```

With `alpha = 1` (this repo), only the trajectory cost `S(τ_k)` enters
the softmax — the update becomes a pure **soft-min over rollout returns**,
identical to MPPI-as-implemented in many practical robotics stacks. This
is the right choice when your cost function already has good
regularisation (e.g. `stop_cost`, `smooth`, `joint_l2`). Set `alpha < 1`
only if you need the IT-MPC penalty for unbounded actions; the Franka
acceleration interface has hard box limits already.

## Appendix B — A worked example of `gamma_seq`

For `gamma = 0.9`, `H = 5` and a per-step cost `c_t = [10, 5, 2, 1, 0.5]`:

```
gamma_seq          = [1,    0.9,  0.81,  0.729, 0.6561]
gamma_seq · cost   = [10,   4.5,  1.62,  0.729, 0.328]
flip → cumsum → flip   ↓
                   = [17.18, 7.18, 2.68,  1.06,  0.328]
÷ gamma_seq        = [17.18, 7.97, 3.30,  1.45,  0.50]      = C_t

C_0 = 17.18  ⇒ this is the value MPPI uses in the softmax.
```

Verifying by direct expansion: `C_0 = 10 + 0.9·5 + 0.81·2 + 0.729·1 + 0.6561·0.5 = 17.18` ✓.

