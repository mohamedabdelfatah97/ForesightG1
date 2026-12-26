# ForesightG1

**Predictive whole-body control for Unitree G1 on dynamic, time-varying terrain.**

ForesightG1 investigates whether a humanoid can reason about how both **its body and the environment will evolve in the near future** before committing to an action.

The long-term goal is to compare reactive control against predictive control for dynamic traversal tasks involving moving platforms, unstable footholds, recovery, replanning, and eventually whole-body contact.

---

## Training Progress

### Riding a Moving Platform

<img src="media/g1_moving_platform.gif" width="860">

G1 steps onto a 10 cm platform that slides 0.75 m to each side, at up to 1.2 m/s, and rides it. The model trained only on a still platform loses its balance. The model trained on moving platforms learned a wide stance by itself. In simulation, 697 of 700 robots rode the platform to the end, across seven peak speeds from 0 to 1.2 m/s.

This policy is reactive: its steering follows the platform's current position, read from the simulator. It is the baseline for a predictive version.

<table>
<tr>
<td align="center" width="50%">

### Before Training

<img src="media/g1_untrained.gif" width="420">

Zero-action G1 with no learned stabilization or locomotion.

</td>
<td align="center" width="50%">

### After Training

<img src="media/g1_trained.gif" width="420">

G1 after 10,000 PPO iterations, demonstrating stable commanded locomotion.

</td>
</tr>
</table>

### Stepping onto a Platform

<img src="media/g1_step_up.gif" width="860">

The same start on a 10 cm platform: the walking model before step-up training, an early step-up model, and the final one after 1,000 more PPO iterations. In a 100-robot simulation test, all 100 stepped up and stood still. G1 gets the ground heights around it from the simulator, with 1 cm of noise. Camera-based sensing comes later.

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