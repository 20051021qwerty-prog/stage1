import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
import imageio


class RobustPendulumWrapper(gym.Wrapper):
    """
    面向 Sim2Real 与抗突发推搡的鲁棒训练封装器：
    1. 扩大初始状态分布（大倾角/大角速度），消除分布外状态（OOD）盲区；
    2. 域随机化（Domain Randomization）：每局随机缩放重力 0.8x ~ 1.6x；
    3. 训练期随机外力推搡：每步以小概率对摆杆施加突发角速度冲击；
    4. 轻量奖励塑形：在存活奖励基础上引导小偏角、回中与低能耗平滑控制。
    """

    def __init__(self, env, impulse_prob=0.015, max_impulse=1.5):
        super().__init__(env)
        self.base_gravity = float(env.unwrapped.model.opt.gravity[2])
        self.impulse_prob = impulse_prob
        self.max_impulse = max_impulse

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        rng = self.np_random

        # 1. 域随机化：重力加速度随机在 0.8x ~ 1.6x 之间变化
        gravity_scale = float(rng.uniform(0.8, 1.6))
        self.env.unwrapped.model.opt.gravity[2] = self.base_gravity * gravity_scale

        # 2. 80% 概率注入大范围初始倾角与角速度，避免策略只见过 0 附近小状态
        if rng.random() < 0.8:
            qpos = self.env.unwrapped.data.qpos.copy()
            qvel = self.env.unwrapped.data.qvel.copy()
            qpos[0] = float(rng.uniform(-0.35, 0.35))
            qpos[1] = float(rng.uniform(-0.14, 0.14))
            qvel[0] = float(rng.uniform(-0.5, 0.5))
            qvel[1] = float(rng.uniform(-1.0, 1.0))
            self.env.unwrapped.set_state(qpos, qvel)
            obs = self.env.unwrapped._get_obs()
        return obs, info

    def step(self, action):
        # 3. 随机突发外力冲击：训练智能体从剧烈推搡中快速恢复
        if self.np_random.random() < self.impulse_prob:
            qpos = self.env.unwrapped.data.qpos.copy()
            qvel = self.env.unwrapped.data.qvel.copy()
            qvel[1] += float(self.np_random.uniform(-self.max_impulse, self.max_impulse))
            self.env.unwrapped.set_state(qpos, qvel)

        obs, reward, terminated, truncated, info = self.env.step(action)
        x, theta, _, _ = obs
        u = float(np.asarray(action).reshape(-1)[0])

        # 4. 轻量奖励塑形：抑制摆角偏离、位置漂移和无意义大能耗抖动
        shaped_reward = reward - 0.15 * (theta ** 2) - 0.02 * (x ** 2) - 0.005 * (u ** 2)
        return obs, float(shaped_reward), terminated, truncated, info


def make_robust_env(seed):
    def _init():
        env = gym.make("InvertedPendulum-v5")
        env = RobustPendulumWrapper(env, impulse_prob=0.015, max_impulse=1.5)
        env.reset(seed=seed)
        return env
    return _init


if __name__ == "__main__":
    # 4 个并行环境加快鲁棒采样效率
    n_envs = 4
    env = DummyVecEnv([make_robust_env(42 + i) for i in range(n_envs)])

    model = PPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=3e-4,
        n_steps=1024,
        batch_size=128,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        ent_coef=0.001,
        verbose=1,
        seed=42,
        device="cpu",
    )

    print("开始训练鲁棒 PPO（域随机化 + 随机脉冲推搡 + 奖励塑形，共 200,000 步）...")
    model.learn(total_timesteps=200_000)
    model.save("ppo_inverted_pendulum_robust")
    env.close()
    print("鲁棒 PPO 模型已保存为 ppo_inverted_pendulum_robust.zip")

    # 验收测试（1000 步上限）并录制演示动画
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
    imageio.mimsave("05_ppo_robust.gif", frames, fps=30)
    print(f"鲁棒 PPO 测试坚持步数: {int(total_rew)}/1000，动画已保存为 05_ppo_robust.gif")
