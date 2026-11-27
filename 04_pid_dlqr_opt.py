import gymnasium as gym
import numpy as np
from scipy.linalg import expm, solve_discrete_are
import imageio


class OptimizedPIDController:
    """优化版经典 PID：针对 dt=0.04s(25Hz) 离散采样周期降增益匹配，并加入抗积分饱和"""

    def __init__(
        self,
        kp_theta=8.0,
        ki_theta=0.0,
        kd_theta=1.5,
        kp_x=0.6,
        kd_x=1.0,
        int_limit=0.5,
    ):
        self.kp_theta = kp_theta
        self.ki_theta = ki_theta
        self.kd_theta = kd_theta
        self.kp_x = kp_x
        self.kd_x = kd_x
        self.int_limit = int_limit
        self.int_theta = 0.0

    def reset(self):
        self.int_theta = 0.0

    def act(self, obs, dt=0.04):
        x, theta, x_dot, theta_dot = obs
        self.int_theta = float(np.clip(self.int_theta + theta * dt, -self.int_limit, self.int_limit))
        u = (
            self.kp_theta * theta
            + self.ki_theta * self.int_theta
            + self.kd_theta * theta_dot
            + self.kp_x * x
            + self.kd_x * x_dot
        )
        return np.array([np.clip(u, -3.0, 3.0)], dtype=np.float32)


class DiscreteLQRController:
    """
    优化版现代控制（选项 A）：
    1. 基于拉格朗日刚体动力学（含真实质量 M/m、摆杆质心距 lc、转动惯量 Ic、关节阻尼 bx/b_theta）
       解析推导连续时间状态空间矩阵 (A_c, B_c)；
    2. 按 MuJoCo 实际控制周期 dt=0.04s 做零阶保持（ZOH）精确离散化得到 (A_d, B_d)；
    3. 求解离散时间代数 Riccati 方程（DARE）得到最优离散状态反馈增益矩阵 K。
    """

    def __init__(
        self,
        M=10.471976,
        m=5.018592,
        lc=0.300000,
        Ic=0.188750,
        bx=1.0,
        b_theta=1.0,
        g=9.81,
        gear=100.0,
        dt=0.04,
        Q_diag=(1.0, 20.0, 0.5, 1.0),
        R_val=1.0,
        verbose=True,
    ):
        # 1. 拉格朗日刚体动力学平衡点线性化：Mq * q_ddot + Dq * q_dot + Gq * q = [gear, 0]^T * u
        Mq = np.array([
            [M + m, m * lc],
            [m * lc, Ic + m * lc ** 2],
        ])
        Dq = np.array([
            [bx, 0.0],
            [0.0, b_theta],
        ])
        Gq = np.array([
            [0.0, 0.0],
            [0.0, -m * g * lc],
        ])
        Mq_inv = np.linalg.inv(Mq)

        # 连续状态空间矩阵：状态 x_vec = [x, theta, x_dot, theta_dot]^T
        self.A_c = np.zeros((4, 4))
        self.A_c[:2, 2:] = np.eye(2)
        self.A_c[2:, :2] = -Mq_inv @ Gq
        self.A_c[2:, 2:] = -Mq_inv @ Dq

        self.B_c = np.zeros((4, 1))
        self.B_c[2:, 0] = Mq_inv @ np.array([gear, 0.0])

        # 2. 零阶保持（ZOH）精确离散化：exp([[A_c, B_c], [0, 0]] * dt)
        aug = np.zeros((5, 5))
        aug[:4, :4] = self.A_c * dt
        aug[:4, 4:5] = self.B_c * dt
        exp_aug = expm(aug)
        self.A_d = exp_aug[:4, :4]
        self.B_d = exp_aug[:4, 4:5]

        # 3. 求解离散代数 Riccati 方程（DARE）
        Q = np.diag(Q_diag)
        R = np.array([[R_val]])
        P = solve_discrete_are(self.A_d, self.B_d, Q, R)
        self.K = np.linalg.inv(R + self.B_d.T @ P @ self.B_d) @ (self.B_d.T @ P @ self.A_d)

        eigvals = np.linalg.eigvals(self.A_d - self.B_d @ self.K)
        if verbose:
            print("DLQR 最优离散状态反馈矩阵 K =", np.round(self.K, 3))
            print("DLQR 闭环离散极点模长 |lambda| =", np.round(np.abs(eigvals), 3))

    def reset(self):
        pass

    def act(self, obs):
        u = float((-self.K @ obs)[0])
        return np.array([np.clip(u, -3.0, 3.0)], dtype=np.float32)


def test_controller(name, controller, save_gif=False, gif_name=None):
    env = gym.make("InvertedPendulum-v5", render_mode="rgb_array")
    obs, _ = env.reset(seed=42)
    controller.reset()
    frames = []
    max_angle = 0.0
    actions = []
    for step in range(500):
        if save_gif and step < 250:
            frames.append(env.render())
        action = controller.act(obs)
        obs, reward, terminated, truncated, _ = env.step(action)
        max_angle = max(max_angle, abs(obs[1]))
        actions.append(float(action[0]))
        if terminated or truncated:
            print(f"[{name}] 坚持步数: {step + 1}/500 | 最大偏角: {max_angle:.4f} rad | 平均能耗: {np.mean(np.square(actions)):.5f}")
            break
    else:
        print(f"[{name}] 完美稳住全部 500 步！最大偏角: {max_angle:.4f} rad | 平均能耗: {np.mean(np.square(actions)):.5f}")
    env.close()
    if save_gif and frames and gif_name:
        imageio.mimsave(gif_name, frames, fps=30)
        print(f"动画已保存为 {gif_name}")


if __name__ == "__main__":
    test_controller("PID_Opt", OptimizedPIDController(), save_gif=True, gif_name="04_pid_opt.gif")
    test_controller("DLQR_Opt", DiscreteLQRController(), save_gif=True, gif_name="04_dlqr_opt.gif")
