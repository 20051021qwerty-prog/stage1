import gymnasium as gym
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.linalg import solve_continuous_are
from stable_baselines3 import PPO


class PIDController:
    def __init__(self, kp_theta=35.0, kd_theta=6.0, kp_x=1.2, kd_x=1.8):
        self.kp_theta, self.kd_theta = kp_theta, kd_theta
        self.kp_x, self.kd_x = kp_x, kd_x

    def reset(self):
        pass

    def act(self, obs):
        x, theta, x_dot, theta_dot = obs
        u = self.kp_theta * theta + self.kd_theta * theta_dot + self.kp_x * x + self.kd_x * x_dot
        return np.array([np.clip(u, -3.0, 3.0)], dtype=np.float32)


class LQRController:
    def __init__(self, M=10.0, m=1.0, l=0.3, g=9.81):
        A = np.array([
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.0, -m * g / M, 0.0, 0.0],
            [0.0, (M + m) * g / (M * l), 0.0, 0.0],
        ])
        B = np.array([[0.0], [0.0], [100.0 / M], [-100.0 / (M * l)]])
        Q = np.diag([1.0, 20.0, 1.0, 2.0])
        R = np.array([[0.1]])
        P = solve_continuous_are(A, B, Q, R)
        self.K = np.linalg.inv(R) @ B.T @ P

    def reset(self):
        pass

    def act(self, obs):
        return np.array([np.clip(float((-self.K @ obs)[0]), -3.0, 3.0)], dtype=np.float32)


class PPOWrapper:
    def __init__(self, model_path="ppo_inverted_pendulum"):
        self.model = PPO.load(model_path, device="cpu")

    def reset(self):
        pass

    def act(self, obs):
        action, _ = self.model.predict(obs, deterministic=True)
        return action


def run_episode(controller, scenario="normal", max_steps=300):
    env = gym.make("InvertedPendulum-v5")
    obs, _ = env.reset(seed=42)
    controller.reset()

    # 统一设置较大的初始偏角（0.10 rad ≈ 5.7度），方便观察动态响应曲线
    qpos = env.unwrapped.data.qpos.copy()
    qvel = env.unwrapped.data.qvel.copy()
    qpos[1] = 0.10
    qvel[:] = 0.0
    env.unwrapped.set_state(qpos, qvel)

    # 工况3：把重力加大到 1.5 倍，模拟 Sim2Real 模型参数失配
    if scenario == "gravity_shift":
        env.unwrapped.model.opt.gravity[2] *= 1.5

    obs = env.unwrapped._get_obs()
    angles, actions = [], []

    for step in range(max_steps):
        # 工况2：第 120 步施加一次突发横向角速度推搡干扰
        if scenario == "disturbance" and step == 120:
            qpos_cur = env.unwrapped.data.qpos.copy()
            qvel_cur = env.unwrapped.data.qvel.copy()
            qvel_cur[1] += 1.2  # 突然戳一下摆杆！
            env.unwrapped.set_state(qpos_cur, qvel_cur)
            obs = env.unwrapped._get_obs()

        action = controller.act(obs)
        obs, reward, terminated, truncated, _ = env.step(action)
        angles.append(obs[1])
        actions.append(float(action[0]))
        if terminated or truncated:
            break

    env.close()
    angles = np.array(angles)
    actions = np.array(actions)
    return {
        "angles": angles,
        "actions": actions,
        "steps": len(angles),
        "max_abs_theta": float(np.max(np.abs(angles))),
        "rmse_theta": float(np.sqrt(np.mean(angles ** 2))),
        "energy": float(np.mean(actions ** 2)),
    }


if __name__ == "__main__":
    controllers = {
        "PID": PIDController(),
        "LQR": LQRController(),
        "PPO": PPOWrapper("ppo_inverted_pendulum"),
    }
    scenarios = [
        ("normal", "Scenario 1: Initial Tilt (0.10 rad)"),
        ("disturbance", "Scenario 2: Sudden Impulse @ Step 120"),
        ("gravity_shift", "Scenario 3: 1.5x Gravity Shift (Sim2Real Gap)"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), sharey=True)
    rows = []

    for ax, (sc_key, sc_title) in zip(axes, scenarios):
        for name, ctrl in controllers.items():
            res = run_episode(ctrl, scenario=sc_key)
            ax.plot(res["angles"], label=f"{name} ({res['steps']} steps)", linewidth=2)
            rows.append({
                "Scenario": sc_key,
                "Method": name,
                "Survival_Steps": res["steps"],
                "Max_Angle_rad": round(res["max_abs_theta"], 4),
                "RMSE_Angle_rad": round(res["rmse_theta"], 4),
                "Mean_Control_Energy": round(res["energy"], 4),
            })
        ax.axhline(0.0, color="gray", linestyle="--", linewidth=0.8)
        ax.set_title(sc_title, fontsize=11)
        ax.set_xlabel("Simulation Step")
        ax.grid(True, alpha=0.3)
        ax.legend()

    axes[0].set_ylabel("Pole Angle theta (rad)")
    plt.tight_layout()
    plt.savefig("benchmark_comparison.png", dpi=200)
    df = pd.DataFrame(rows)
    df.to_csv("results_summary.csv", index=False)
    print("\n=== PID vs LQR vs PPO 对照实验汇总表 ===")
    print(df.to_string(index=False))
    print("\n高清对比图已保存为 benchmark_comparison.png，指标表已保存为 results_summary.csv！")