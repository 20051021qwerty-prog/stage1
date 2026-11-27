import gymnasium as gym
import numpy as np
from scipy.linalg import solve_continuous_are
import imageio


class PIDController:
    """经典控制：针对摆杆角度 + 轻微位置回中的串级/加权 PID"""
    def __init__(self, kp_theta=35.0, ki_theta=0.0, kd_theta=6.0, kp_x=1.2, kd_x=1.8):
        self.kp_theta = kp_theta
        self.ki_theta = ki_theta
        self.kd_theta = kd_theta
        self.kp_x = kp_x
        self.kd_x = kd_x
        self.int_theta = 0.0

    def reset(self):
        self.int_theta = 0.0

    def act(self, obs, dt=0.04):
        x, theta, x_dot, theta_dot = obs
        self.int_theta += theta * dt
        # 当摆杆向右倾(theta>0)，小车需要向右加速推过去接住它(u>0)
        u = (
            self.kp_theta * theta
            + self.ki_theta * self.int_theta
            + self.kd_theta * theta_dot
            + self.kp_x * x
            + self.kd_x * x_dot
        )
        return np.array([np.clip(u, -3.0, 3.0)], dtype=np.float32)


class LQRController:
    """现代控制：基于线性化状态空间模型 (A, B) 求解最优状态反馈 u = -Kx"""
    def __init__(self, M=10.0, m=1.0, l=0.3, g=9.81, Q_diag=(1.0, 20.0, 1.0, 2.0), R_val=0.1):
        # 倒立摆在竖直平衡点线性化状态空间矩阵 (对应 865 现代控制标准型)
        # 状态向量 x_vec = [x, theta, x_dot, theta_dot]^T
        # 注：MuJoCo InvertedPendulum-v5 近似参数，LQR 具备一定模型误差容忍度
        A = np.array([
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.0, -m * g / M, 0.0, 0.0],
            [0.0, (M + m) * g / (M * l), 0.0, 0.0],
        ])
        # 注意 MuJoCo 中 gear=100 作用力缩放，通过等效 B 矩阵体现
        force_scale = 100.0
        B = np.array([
            [0.0],
            [0.0],
            [force_scale / M],
            [-force_scale / (M * l)],
        ])
        Q = np.diag(Q_diag)
        R = np.array([[R_val]])

        # 求解连续时间代数 Riccati 方程：A^T P + P A - P B R^-1 B^T P + Q = 0
        P = solve_continuous_are(A, B, Q, R)
        self.K = np.linalg.inv(R) @ B.T @ P  # (1, 4) 最优反馈增益矩阵
        print("LQR 求得的最优状态反馈矩阵 K =", np.round(self.K, 3))

    def reset(self):
        pass

    def act(self, obs):
        u = float((-self.K @ obs)[0])
        return np.array([np.clip(u, -3.0, 3.0)], dtype=np.float32)


def test_controller(name, controller, save_gif=False):
    env = gym.make("InvertedPendulum-v5", render_mode="rgb_array")
    obs, _ = env.reset(seed=42)
    controller.reset()
    frames = []
    max_angle = 0.0
    for step in range(500):
        if save_gif and step < 250:
            frames.append(env.render())
        action = controller.act(obs)
        obs, reward, terminated, truncated, _ = env.step(action)
        max_angle = max(max_angle, abs(obs[1]))
        if terminated or truncated:
            print(f"[{name}] 坚持步数: {step + 1}/500 | 最大偏角: {max_angle:.4f} rad")
            break
    else:
        print(f"[{name}] 完美稳住全部 500 步！最大偏角: {max_angle:.4f} rad")
    env.close()
    if save_gif and frames:
        imageio.mimsave(f"02_{name.lower()}.gif", frames, fps=30)


if __name__ == "__main__":
    test_controller("PID", PIDController(), save_gif=True)
    test_controller("LQR", LQRController(), save_gif=True)