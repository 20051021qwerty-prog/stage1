# Stage 1：PID / LQR vs PPO 倒立摆抗扰动对比实验
基于 MuJoCo (`InvertedPendulum-v5`) 的经典控制、现代最优控制与深度强化学习对照实验。
## 1. 控制效果动画对比
| 随机推力（无控制） | 经典 PID 控制 |
| :---: | :---: |
| ![Random](01_random_fall.gif) | ![PID](02_pid.gif) |
| 现代最优 LQR 控制 | 深度强化学习 PPO 控制 |
| :---: | :---: |
| ![LQR](02_lqr.gif) | ![PPO](03_ppo_control.gif) |
## 2. 三工况抗扰动与 Sim2Real 对比曲线
![Benchmark Comparison](benchmark_comparison.png)
