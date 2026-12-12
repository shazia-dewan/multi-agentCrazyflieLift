# Multi-Agent Reinforcement Learning for Cooperative Path-Following and Safe Navigation on Crazyflie Drones

## 🧑 Student
- Name: Shazia Dewan, Sabirin Said, Samira Dayib
- Degree: Honours BSc Computer Science, Honours BSc Computer Science
- Supervisor: Prof. Colin Bellinger
- Start Date: 2026-09-09

## 🎯 Project Overview
- **Goal**: Multi-agent reinforcement learning applied to Crazyflie drones for cooperative moving-target following
- **Platform**: Crazyflie (simulation and on real drones, with OptiTrack)
- **Methods**: PPO (one drone) and MAPPO (two drones)

## 📅 Roadmap
| Date       | Milestone                 | Status  |
|------------|---------------------------|---------|
| 2025-09-14 | Environment setup         | Done ✅  |
| 2025-09-28 | Single-agent baseline, Single-agent successful target hover in small XYZ      | Done ✅  |
| 2025-10-12 | Implement Opti-Track   | Done ✅ |
| 2025-10-19 | Both drones flying (PPO and MAPPO) work on OptiTrack   | Done ✅ |
| 2025-10-31 | Train sim to follow moving target on PPO and test on hardware  | Done ✅ |
| 2025-11-30 | Train sim to follow moving target on MAPPO and test on hardware   | Done ✅ |
| 2026-12-09 | Best two-drone hardware flight (see Results) | Done ✅ |

## Results

Checkpoints: `code/rl_models/gpu/ppo_moving_target.pkl` (one drone) and `code/rl_models/gpu/MAPPO_moving_target_checkpoint` (two drones).

### Training

![PPO moving-target training](results/PPO_graph_moving_target.png)

![MAPPO moving-target training](results/MAPPO_graph_moving_target.png)

### Simulation

- [PPO, one drone](videos/PPO_sim_moving_target.mp4)
- [MAPPO, two drones](videos/MAPPO_sim_moving_target.mp4)

### Hardware

- [PPO, one drone](videos/PPO_moving_target.mp4)
- [MAPPO, two drones](videos/MAPPO_moving_target.mov)

## 📂 Repo Structure
- docs/ – Documentation, and the report and slides in `docs/Deliverables`
- code/ – Training notebooks, hardware script, and model checkpoints
- results/ – Training plots
- videos/ – Simulation and hardware clips

