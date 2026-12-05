# eval_thesis.py — 논문 수치 재현용 통합 평가 스크립트 (시드 고정)
import sys, json, argparse
import numpy as np
from scipy.spatial.transform import Rotation as R
from stable_baselines3 import PPO

import config
from envs.quadrotor_env import QuadrotorEnv
from envs.wrappers import HistoryBufferWrapper
from baselines.pid_controller import CascadedPIDController

TARGET = np.array([0.0, 0.0, 1.0])
DEFAULT_PID = dict(kp_att_rp=8.0, kd_att_rp=0.8, kp_att_yaw=3.0, kd_att_yaw=0.4)


def run_episode(ctrl, model, seed, gust, k_hist=config.HISTORY_LENGTH, stress=None, pid_gains=None):
    config.STEP_GUST_MAGNITUDE = np.array([gust, 0.0, 0.0], dtype=np.float32)
    raw = QuadrotorEnv(enable_dr=False)
    env = HistoryBufferWrapper(raw, history_length=k_hist)
    obs, _ = env.reset(seed=seed)
    if stress:
        raw.mass = config.MASS * stress["mass"]
        raw.I = np.array([config.I_XX, config.I_YY, config.I_ZZ], dtype=np.float32) * stress["inertia"]
        raw.motor_tau = stress["tau"]
        raw.drag_coeff = stress.get("drag", raw.drag_coeff)
    pid = None
    if ctrl == "pid":
        pid = CascadedPIDController(dt=config.DT)
        for k, v in (pid_gains or {}).items():
            setattr(pid, k, v)
    P, A, Y = [], [], []
    step, done = 0, False
    while step < config.MAX_STEPS and not done:
        a = pid.compute_action(raw.state, target_pos=TARGET) if pid else model.predict(obs, deterministic=True)[0]
        P.append(raw.state["pos"].copy()); A.append(np.array(a).copy())
        Y.append(R.from_matrix(raw.state["rot"]).as_euler("xyz")[2])
        obs, _, term, trunc, _ = env.step(a)
        step += 1
        done = term or trunc
    P, A, Y = np.array(P), np.array(A), np.array(Y)
    t = np.arange(len(P)) * config.DT
    err = np.linalg.norm(P - TARGET, axis=1)
    post = t >= 3.0
    ss = t >= 5.0
    # 정착시간: 돌풍 종료(3.8s) 후 5cm 이내 0.5s 유지
    settle = None
    idx = np.where(t >= 3.8)[0]
    if len(idx):
        w = err[idx[0]:] <= 0.05
        for i in range(len(w) - 25 + 1):
            if w[i:i + 25].all():
                settle = t[idx[0] + i] - 3.8; break
    return dict(
        survived=step >= config.MAX_STEPS,
        rmse=float(np.sqrt(np.mean(err ** 2))),
        max_disp=float(err[post].max() if post.any() else err.max()),
        jitter=float(np.mean(np.sum(np.diff(A, axis=0) ** 2, axis=1))) if len(A) > 1 else 0.0,
        z_ss=float(P[ss, 2].mean()) if ss.any() else float(P[-max(1, len(P) // 5):, 2].mean()),
        yaw_max_deg=float(np.degrees(np.abs(Y).max())),
        settle=settle,
    )


def summarize(rs):
    out = {"n": len(rs), "survival": 100.0 * np.mean([r["survived"] for r in rs])}
    for k in ["rmse", "max_disp", "jitter", "z_ss", "yaw_max_deg"]:
        v = np.array([r[k] for r in rs]); out[k] = (float(v.mean()), float(v.std()))
    s = [r["settle"] for r in rs if r["settle"] is not None]
    out["settled_ratio"] = 100.0 * len(s) / len(rs)
    out["settle"] = (float(np.mean(s)), float(np.std(s))) if s else None
    return out


def evaluate(ctrl, model, gust, n, seed0, **kw):
    return summarize([run_episode(ctrl, model, seed0 + i, gust, **kw) for i in range(n)])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--out", default="results/thesis_eval.json")
    args = ap.parse_args()
    n = args.n
    M = {k: PPO.load(p, device="cpu") for k, p in {
        "vanilla": "models/best_model/best_model.zip",
        "dr": "models/dr_best_model/best_model.zip",
        "vanilla_final": "models/ppo_quadrotor_final.zip",
        "dr_final": "models/dr_model/ppo_dr_final.zip",
        "k0": "models/ablation/ppo_k0.zip", "k2": "models/ablation/ppo_k2.zip", "k4": "models/ablation/ppo_k4.zip",
        "no_mass": "models/ablation_dr/ppo_no_mass_dr.zip", "no_tau": "models/ablation_dr/ppo_no_tau_dr.zip",
    }.items()}
    res = {}
    # 1) 풍속별 외란 벤치마크
    res["wind"] = {}
    for g in [0.0, 2.0, 5.0, 8.0]:
        res["wind"][g] = {
            "pid_original": evaluate("pid", None, g, n, 3000, pid_gains=DEFAULT_PID),
            "pid_tuned": evaluate("pid", None, g, n, 3000),
            "vanilla": evaluate("rl", M["vanilla"], g, n, 3000),
            "dr": evaluate("rl", M["dr"], g, n, 3000),
        }
        print("wind", g, {k: (v["survival"], round(v["max_disp"][0], 3)) for k, v in res["wind"][g].items()}, flush=True)
    # 2) 스트레스 테스트 (질량+30%, 관성+30%, tau 50ms, 돌풍 4 m/s)
    st = dict(mass=1.3, inertia=1.3, tau=0.050)
    res["stress"] = {k: evaluate(c, M.get(k), 4.0, n, 1000, stress=st)
                     for k, c in [("pid_tuned", "pid"), ("vanilla", "rl"), ("dr", "rl")]}
    print("stress", {k: (v["survival"], round(v["z_ss"][0], 3), round(v["jitter"][0], 5)) for k, v in res["stress"].items()}, flush=True)
    # 3) 단일 요인 분리 (질량만 / 지연만)
    res["stress_mass_only"] = {k: evaluate("rl", M[k], 4.0, n, 1000, stress=dict(mass=1.3, inertia=1.3, tau=0.020))
                               for k in ["vanilla", "dr", "no_mass", "no_tau"]}
    res["stress_tau_only"] = {k: evaluate("rl", M[k], 4.0, n, 1000, stress=dict(mass=1.0, inertia=1.0, tau=0.050))
                              for k in ["vanilla", "dr", "no_mass", "no_tau"]}
    res["stress_both_ablation"] = {k: evaluate("rl", M[k], 4.0, n, 1000, stress=st) for k in ["no_mass", "no_tau"]}
    # 4) 관측 이력 소거 (6 m/s)
    res["history"] = {k: evaluate("rl", M[k], 6.0, n, 7000, k_hist=int(k[1])) for k in ["k0", "k2", "k4"]}
    print("history", {k: (v["survival"], round(v["rmse"][0], 3)) for k, v in res["history"].items()}, flush=True)
    # 5) best vs final 체크포인트 (8 m/s)
    res["ckpt_8ms"] = {k: evaluate("rl", M[k], 8.0, n, 3000) for k in ["vanilla_final", "dr_final"]}
    json.dump(res, open(args.out, "w"), indent=1, default=str)
    print("saved", args.out)
