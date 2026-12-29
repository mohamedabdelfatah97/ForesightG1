# ForesightG1

**Predictive whole-body control for Unitree G1 on dynamic, time-varying terrain.**

ForesightG1 investigates whether a humanoid can reason about how both **its body and the environment will evolve in the near future** before committing to an action.

The long-term goal is to compare reactive control against predictive control for dynamic traversal tasks involving moving platforms, unstable footholds, recovery, replanning, and eventually whole-body contact.

---

## Training Progress

From the first steps to the latest result.

### 1. Learning to Walk

<table>
<tr>
<td align="center" width="50%">

**Before training**

<img src="media/g1_untrained.gif" width="380">

Zero-action G1 with no learned stabilization or locomotion.

</td>
<td align="center" width="50%">

**After training**

<img src="media/g1_trained.gif" width="380">

G1 after 10,000 PPO iterations, demonstrating stable commanded locomotion.

</td>
</tr>
</table>

### 2. Stepping onto a Platform

<img src="media/g1_step_up.gif" width="860">

The same start on a 10 cm platform: the walking model before step-up training, an early step-up model, and the final one after 1,000 more PPO iterations. In a 100-robot simulation test, all 100 stepped up and stood still. In this stage, G1 gets the ground heights around it from the simulator, with 1 cm of noise.

### 3. Riding a Moving Platform

<img src="media/g1_moving_platform.gif" width="860">

G1 steps onto a 10 cm platform that slides 0.75 m to each side, at up to 1.2 m/s, and rides it. The model trained only on a still platform loses its balance. The model trained on moving platforms learned a wide stance by itself. In simulation, 697 of 700 robots rode the platform to the end, across seven peak speeds from 0 to 1.2 m/s. The platform's position still comes from the simulator.

### 4. Using Only Its Own Sensors

<img src="media/g1_own_sensors.gif" width="860">

The same task at 1.2 m/s, without any exact values from the simulator. G1 works out its own movement and the platform's position from its simulated IMU, joint encoders, depth camera and LiDAR, including their delays, noise and missing data. In the LiDAR view, the green square is where G1 believes the platform is, and the white square is where it really is.

| Platform peak speed | Rode it with exact values | Rode it with sensors only |
|---|---|---|
| 0.0 m/s | 100% | 100% |
| 0.4 m/s | 99% | 98% |
| 0.8 m/s | 100% | 93% |
| 1.2 m/s | 100% | 89% |

Results are from 100 simulated robots per speed and column. This policy is reactive: it follows where the platform is now. It is the baseline for the predictive version, which comes next.

### 5. Knowing Where the Platform Will Be

G1 now watches the platform, learns its rhythm, and predicts where it will be over the next second. That forecast is a new input of its policy. A reactive twin got the same training, but its input assumes that the platform keeps its present speed. Both started from the model of stage 4 and trained for 500 PPO iterations on platforms up to 2.0 m/s, twice, with different random seeds.

| Platform peak speed | Stage 4 model | Reactive twin (run 1 / run 2) | Predictive (run 1 / run 2) |
|---|---|---|---|
| 0.8 m/s | 99% / 98% | 34% / 39% | 80% / 96% |
| 1.2 m/s | 97% / 97% | 19% / 20% | 94% / 96% |
| 1.6 m/s | 0% / 0% | 0% / 0% | 28% / 38% |
| 2.0 m/s | 0% / 0% | 0% / 0% | 0% / 0% |

Each number is the share of 200 simulated robots that rode the platform near its centre for the final 5 s, using only their own sensors. The predictive version is the first to ride at 1.6 m/s. These results do not yet prove that the forecast is the reason: the reactive twin got worse than the model it started from, so its input may have misled it. A version trained without either input will show which it is.

---

## Current Status

### Milestone 0 — Simulation Baseline ✅

Validated the official Unitree G1 environment using GPU-accelerated MuJoCo / mjlab.

Baseline stack:

- Unitree G1 — 29 DoF
- mjlab 1.2.0
- MuJoCo 3.6.0
- MuJoCo-Warp 3.5.0
- Warp 1.12.1
- PyTorch 2.13.0 + CUDA 13.0

Simulation, observations, actions, rewards, commands, termination logic, and GPU physics were successfully validated.

---

### Milestone 1 — PPO Training Pipeline ✅

Validated the complete reinforcement-learning pipeline for `Unitree-G1-Flat`:

```text
G1 Simulation
      ↓
Parallel Rollouts
      ↓
PPO Optimization
      ↓
Checkpoint
      ↓
Policy Reload
      ↓
G1 Inference
```

---

### Milestone 2 — Stepping onto a Still Platform ✅

G1 walks to a 10 cm platform, steps onto it and stands still at its centre.

---

### Milestone 3 — Riding a Moving Platform ✅

G1 steps onto a platform that slides at up to 1.2 m/s, and rides it.

---

### Milestone 4 — Onboard Sensing ✅

G1 does the same task using only its simulated onboard sensors.

---

### Milestone 5 — Reactive vs. Predictive Control (next)

G1 learns the platform's motion and aims for where it will be, not where it is now. Both versions will face the same platforms with the same sensors.
