import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from benchmark_compare import (
    PIDController,
    LQRController,
    PPOWrapper,
    run_episode,
)
from importlib import import_module

opt_mod = import_module("04_pid_dlqr_opt")
OptimizedPIDController = opt_mod.OptimizedPIDController
DiscreteLQRController = opt_mod.DiscreteLQRController


def run_episode_with_sat(controller, scenario="normal", max_steps=300):
    res = run_episode(controller, scenario=scenario, max_steps=max_steps)
    res["sat_ratio_pct"] = float(np.mean(np.abs(res["actions"]) >= 2.99) * 100.0)
    return res


def find_max_impulse(controller, max_steps=300):
    """测量第 120 步突发推搡时，控制器能撑满 300 步的极限角速度冲击（rad/s）"""
    import gymnasium as gym

    best = 0.0
    for imp in np.arange(0.5, 4.1, 0.25):
        env = gym.make("InvertedPendulum-v5")
        obs, _ = env.reset(seed=42)
        controller.reset()
        qpos = env.unwrapped.data.qpos.copy()
        qvel = env.unwrapped.data.qvel.copy()
        qpos[1] = 0.0
        qvel[:] = 0.0
        env.unwrapped.set_state(qpos, qvel)
        obs = env.unwrapped._get_obs()
        survived = True
        for step in range(max_steps):
            if step == 120:
                qpos_cur = env.unwrapped.data.qpos.copy()
                qvel_cur = env.unwrapped.data.qvel.copy()
                qvel_cur[1] += float(imp)
                env.unwrapped.set_state(qpos_cur, qvel_cur)
                obs = env.unwrapped._get_obs()
            action = controller.act(obs)
            obs, _, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                survived = False
                break
        env.close()
        if survived:
            best = float(imp)
        else:
            break
    return best


if __name__ == "__main__":
    controllers = {
        "PID (Orig)": PIDController(),
        "PID (Opt)": OptimizedPIDController(),
        "LQR (Orig)": LQRController(),
        "DLQR (Opt)": DiscreteLQRController(verbose=False),
        "PPO (Orig)": PPOWrapper("ppo_inverted_pendulum"),
        "PPO (Robust)": PPOWrapper("ppo_inverted_pendulum_robust"),
    }

    styles = {
        "PID (Orig)":   {"color": "#1f77b4", "ls": "--", "alpha": 0.55, "lw": 1.4},
        "PID (Opt)":    {"color": "#1f77b4", "ls": "-",  "alpha": 0.95, "lw": 2.2},
        "LQR (Orig)":   {"color": "#ff7f0e", "ls": "--", "alpha": 0.55, "lw": 1.4},
        "DLQR (Opt)":   {"color": "#ff7f0e", "ls": "-",  "alpha": 0.95, "lw": 2.2},
        "PPO (Orig)":   {"color": "#2ca02c", "ls": "--", "alpha": 0.55, "lw": 1.4},
        "PPO (Robust)": {"color": "#2ca02c", "ls": "-",  "alpha": 0.95, "lw": 2.2},
    }

    scenarios = [
        ("normal", "Scenario 1: Initial Tilt (0.10 rad)"),
        ("disturbance", "Scenario 2: Sudden Impulse (+1.2 rad/s @ Step 120)"),
        ("gravity_shift", "Scenario 3: 1.5x Gravity Shift (Sim2Real Gap)"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(17, 8.2), sharex=True)
    rows = []

    for col, (sc_key, sc_title) in enumerate(scenarios):
        ax_ang = axes[0, col]
        ax_act = axes[1, col]
        for name, ctrl in controllers.items():
            res = run_episode_with_sat(ctrl, scenario=sc_key)
            st = styles[name]
            ax_ang.plot(
                res["angles"],
                label=f"{name} ({res['steps']})",
                color=st["color"],
                linestyle=st["ls"],
                alpha=st["alpha"],
                linewidth=st["lw"],
            )
            ax_act.plot(
                res["actions"],
                label=name,
                color=st["color"],
                linestyle=st["ls"],
                alpha=st["alpha"],
                linewidth=st["lw"] * 0.9,
            )
            rows.append({
                "Scenario": sc_key,
                "Method": name,
                "Survival_Steps": res["steps"],
                "Max_Angle_rad": round(res["max_abs_theta"], 4),
                "RMSE_Angle_rad": round(res["rmse_theta"], 4),
                "Mean_Control_Energy": round(res["energy"], 4),
                "Saturation_Pct": round(res["sat_ratio_pct"], 1),
            })

        ax_ang.axhline(0.0, color="gray", linestyle=":", linewidth=0.8)
        ax_ang.set_title(sc_title, fontsize=11)
        ax_ang.grid(True, alpha=0.3)
        ax_ang.legend(fontsize=8, ncol=2, loc="best")

        ax_act.axhline(3.0, color="red", linestyle=":", linewidth=0.8, alpha=0.5)
        ax_act.axhline(-3.0, color="red", linestyle=":", linewidth=0.8, alpha=0.5)
        ax_act.set_xlabel("Simulation Step")
        ax_act.set_ylim(-3.3, 3.3)
        ax_act.grid(True, alpha=0.3)

    axes[0, 0].set_ylabel("Pole Angle theta (rad)")
    axes[1, 0].set_ylabel("Control Action u (clip [-3, 3])")
    plt.tight_layout()
    plt.savefig("benchmark_comparison_opt.png", dpi=200)

    df = pd.DataFrame(rows)
    df.to_csv("results_summary_opt.csv", index=False)
    print("\n=== 优化前后六算法三工况对照汇总表 ===")
    print(df.to_string(index=False))

    print("\n=== 极限突发角速度冲击耐受上限测试（第 120 步单次推搡，rad/s） ===")
    for name, ctrl in controllers.items():
        lim = find_max_impulse(ctrl)
        print(f"  {name:14s}: 最大可扛突发角速度冲击 = {lim:.2f} rad/s")

    print("\n高清对比图已保存为 benchmark_comparison_opt.png，指标表已保存为 results_summary_opt.csv！")
