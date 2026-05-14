# Decision-Transformer-Implementation

**Course:** CT-469: Reinforcement Learning — Spring 2026  
**Paper:** Chen et al. (2021). *Decision Transformer: Reinforcement Learning via Sequence Modeling.* NeurIPS 2021.  
**Author:** Muskan Haider — NED University of Engineering & Technology

---

## Overview

This repository contains two experiment notebooks replicating key results from the Decision Transformer paper. Both notebooks compare **Decision Transformer (DT)** against **Conservative Q-Learning (CQL)** and **Behavioral Cloning (BC)** on offline RL benchmarks, using 3 seeds to report mean ± std in the style of the original paper.

---

## Notebooks

### 1. `decision_transformer_cartpole_3_seeds.ipynb` — Discrete Control
Replicates the paper's **discrete action** experiments using CartPole-v1 as a proxy for Atari.

| Component | Detail |
|---|---|
| Environment | CartPole-v1 (Gymnasium) |
| Data collector | DQN (replay-style dataset) |
| Action type | Discrete (0 or 1) |
| DT action head | Embedding + CrossEntropy loss |
| Seeds | 42, 123, 456 |

**Pipeline:**
1. Collect mixed-quality dataset via DQN training
2. Train DT, CQL, and BC on the same offline dataset
3. Evaluate across 3 seeds → report mean ± std
4. Reproduce Figure 3 & Figure 4 style plots

---

### 2. `decision_transformer_pendulum__1_.ipynb` — Continuous Control
Replicates the paper's **continuous action** experiments using Pendulum-v1 as a proxy for MuJoCo.

| Component | Detail |
|---|---|
| Environment | Pendulum-v1 (Gymnasium) |
| Data collector | DDPG with Ornstein-Uhlenbeck noise |
| Action type | Continuous torque ∈ [−2, +2] |
| DT action head | Linear + MSE loss |
| Seeds | 42, 123, 456 |

**Pipeline:**
1. Collect dataset via DDPG training
2. Train DT, BC, CQL on the same offline dataset
3. Evaluate across 3 seeds → report mean ± std
4. Reproduce Figure 3 & Figure 4 style plots

---

## Key Differences Between Notebooks

| | CartPole (Discrete) | Pendulum (Continuous) |
|---|---|---|
| Data collector | DQN | DDPG |
| Action type | Integer (0 or 1) | Float (−2 to +2) |
| DT action embedding | `nn.Embedding` | `nn.Linear` |
| DT loss | CrossEntropy | MSE |
| Reward signal | Positive (+1/step) | Negative (closer to 0 = better) |

---

## Setup

```bash
pip install gymnasium[classic-control] torch numpy matplotlib
```

Run either notebook end-to-end in Jupyter or Google Colab. GPU is recommended but not required.

---

## Reference

```
@article{chen2021decision,
  title={Decision Transformer: Reinforcement Learning via Sequence Modeling},
  author={Chen, Lili and Lu, Kevin and Rajeswaran, Aravind and Lee, Kimin and
          Grover, Aditya and Laskin, Michael and Abbeel, Pieter and Srinivas,
          Aravind and Mordatch, Igor},
  journal={Advances in Neural Information Processing Systems},
  year={2021}
}
```
