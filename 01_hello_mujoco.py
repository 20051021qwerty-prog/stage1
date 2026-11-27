import gymnasium as gym
import imageio
import numpy as np

# 1. 创建 MuJoCo 连续动作倒立摆环境，开启离线画面渲染（无需弹窗也能录视频）
env = gym.make("InvertedPendulum-v5", render_mode="rgb_array")

# 2. 重置环境，固定随机种子保证结果可复现
obs, info = env.reset(seed=42)
print("状态空间维度:", env.observation_space.shape)  # (4,) -> [x位置, theta角度, x_dot速度, theta_dot角速度]
print("动作空间范围:", env.action_space.low, "到", env.action_space.high)  # [-3, 3] 牛顿水平推力

frames = []
for step in range(200):
    frames.append(env.render())  # 截取当前仿真画面
    action = env.action_space.sample()  # 随机乱推小车
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        print(f"随机乱推仅坚持了 {step + 1} 步就倒下了！最终摆角 theta={obs[1]:.3f} rad")
        break

env.close()
imageio.mimsave("01_random_fall.gif", frames, fps=30)
print("动画已保存为 01_random_fall.gif，可在 VS Code 左侧直接点击预览！")