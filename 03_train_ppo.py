import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
import imageio

# 1. 创建训练环境（InvertedPendulum-v5 每次最多 1000 步，满分为 1000）
env = DummyVecEnv([lambda: gym.make("InvertedPendulum-v5")])

# 2. 初始化 PPO 算法（MlpPolicy 表示用多层感知机神经网络作为策略大脑）
# 注：对于小维度向量状态，SB3 的 MLP 在 CPU 上单线程开销极低，也能轻松切 cuda 体验
model = PPO(
    policy="MlpPolicy",
    env=env,
    learning_rate=3e-4,
    n_steps=1024,
    batch_size=64,
    gamma=0.99,
    verbose=1,
    seed=42,
    device="cpu",  # 4维向量MLP用CPU反而更快；二阶/三阶视觉网络则用 device="cuda"
)

print("开始训练 PPO 倒立摆控制器（约 1~2 分钟）...")
model.learn(total_timesteps=80_000)
model.save("ppo_inverted_pendulum")
env.close()
print("PPO 模型已保存为 ppo_inverted_pendulum.zip")

# 3. 验收测试并录制演示动画
eval_env = gym.make("InvertedPendulum-v5", render_mode="rgb_array")
obs, _ = eval_env.reset(seed=42)
frames = []
total_rew = 0.0
for step in range(1000):
    if step < 250:
        frames.append(eval_env.render())
    action, _ = model.predict(obs, deterministic=True)
    obs, rew, terminated, truncated, _ = eval_env.step(action)
    total_rew += rew
    if terminated or truncated:
        break

eval_env.close()
imageio.mimsave("03_ppo_control.gif", frames, fps=30)
print(f"PPO 测试坚持步数: {int(total_rew)}/500，动画已保存为 03_ppo_control.gif")