# eval_v2.py — v2 모델을 논문과 동일한 조건(eval_thesis.py)으로 평가
import sys, json, argparse
import numpy as np
from scipy.spatial.transform import Rotation as R
from stable_baselines3 import PPO
import config
from envs.quadrotor_env_v2 import QuadrotorEnvV2
from envs.wrappers import HistoryBufferWrapper
from eval_thesis import summarize

TARGET = np.array([0.0, 0.0, 1.0])


def run_episode(model, seed, gust, stress=None, k=config.HISTORY_LENGTH, alpha=1.0):
    config.STEP_GUST_MAGNITUDE = np.array([gust, 0.0, 0.0], dtype=np.float32)
    raw = QuadrotorEnvV2(enable_dr=False, random_gust=False, act_alpha=alpha)   # 논문과 같은 고정 x축 돌풍 (3.0~3.8 s)
    env = HistoryBufferWrapper(raw, history_length=k)
    obs, _ = env.reset(seed=seed)
    if stress:
        raw.mass = config.MASS * stress["mass"]
        raw.I = np.array([config.I_XX, config.I_YY, config.I_ZZ], dtype=np.float32) * stress["inertia"]
        raw.motor_tau = stress["tau"]
    P, A, Y = [], [], []
    step, done = 0, False
    while step < config.MAX_STEPS and not done:
        a = model.predict(obs, deterministic=True)[0]
        P.append(raw.state["pos"].copy())
        Y.append(R.from_matrix(raw.state["rot"]).as_euler("xyz")[2])
        obs, _, term, trunc, _ = env.step(a)
        A.append(raw.cmd.copy())   # 모터에 실제 인가된 명령 (필터 후)
        step += 1; done = term or trunc
    P, A, Y = np.array(P), np.array(A), np.array(Y)
    t = np.arange(len(P)) * config.DT
    err = np.linalg.norm(P - TARGET, axis=1)
    settle = None
    idx = np.where(t >= 3.8)[0]
    if len(idx):
        w = err[idx[0]:] <= 0.05
        for i in range(len(w) - 24):
            if w[i:i + 25].all():
                settle = t[idx[0] + i] - 3.8; break
    return dict(survived=step >= config.MAX_STEPS, rmse=float(np.sqrt(np.mean(err ** 2))),
                max_disp=float(err[t >= 3.0].max() if (t >= 3.0).any() else err.max()),
                jitter=float(np.mean(np.sum(np.diff(A, axis=0) ** 2, axis=1))),
                z_ss=float(P[t >= 5.0, 2].mean()) if (t >= 5.0).any() else float(P[-1, 2]),
                yaw_max_deg=float(np.degrees(np.abs(Y).max())), settle=settle)


def evaluate(model, gust, n, seed0, **kw):
    return summarize([run_episode(model, seed0 + i, gust, **kw) for i in range(n)])


def full(model, n=30, alpha=1.0):
    st = dict(mass=1.3, inertia=1.3, tau=0.050)
    res = {"wind": {g: evaluate(model, g, n, 3000, alpha=alpha) for g in [0.0, 2.0, 5.0, 8.0]},
           "stress": evaluate(model, 4.0, n, 1000, stress=st, alpha=alpha),
           "stress_mass_only": evaluate(model, 4.0, n, 1000, stress=dict(mass=1.3, inertia=1.3, tau=0.020), alpha=alpha),
           "stress_tau_only": evaluate(model, 4.0, n, 1000, stress=dict(mass=1.0, inertia=1.0, tau=0.050), alpha=alpha),
           "extreme_mass_1.5": evaluate(model, 4.0, n, 1000, stress=dict(mass=1.5, inertia=1.5, tau=0.050), alpha=alpha)}
    return res


def brief(res):
    w8, s = res["wind"][8.0], res["stress"]
    return (f"8m/s Dmax {w8['max_disp'][0]:.3f} RMSE {w8['rmse'][0]:.3f} jit {w8['jitter'][0]:.4f} "
            f"settled {w8['settled_ratio']:.0f}% | nominal0 RMSE {res['wind'][0.0]['rmse'][0]:.3f} | "
            f"stress z {s['z_ss'][0]:.3f} RMSE {s['rmse'][0]:.3f} jit {s['jitter'][0]:.4f} surv {s['survival']:.0f} | "
            f"m1.5 z {res['extreme_mass_1.5']['z_ss'][0]:.3f} surv {res['extreme_mass_1.5']['survival']:.0f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("models", nargs="+"); ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--out", default=None); ap.add_argument("--alpha", type=float, default=1.0); a = ap.parse_args()
    allres = {}
    for p in a.models:
        r = full(PPO.load(p, device="cpu"), a.n, a.alpha); allres[p] = r
        print(p, "|", brief(r), flush=True)
    if a.out:
        json.dump(allres, open(a.out, "w"), indent=1, default=str)
