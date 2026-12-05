# generate_latex_tables.py
import os
import argparse
import numpy as np
from stable_baselines3 import PPO

import config
from envs.quadrotor_env import QuadrotorEnv
from envs.wrappers import HistoryBufferWrapper
from baselines.pid_controller import CascadedPIDController
from utils.logger import PerformanceEvaluator
from utils.v2_support import load_v2_model, make_v2_eval_env, applied_action


OUTPUT_TEX_PATH = "./results/thesis_tables.tex"
TARGET_ALTITUDE = 1.0


# -------------------------------------------------------------
# 유틸리티 함수
# -------------------------------------------------------------
def load_model_safe(paths):
    for p in paths:
        if os.path.exists(p):
            return PPO.load(p), p
    return None, None


def apply_physical_params(raw_env, mass_scale=1.0, motor_tau=None):
    """env.reset() 직후 물리 파라미터를 안전하게 강제 주입"""
    raw_env.mass = float(config.MASS * mass_scale)
    raw_env.I = np.array(
        [config.I_XX, config.I_YY, config.I_ZZ], dtype=np.float32
    ) * float(mass_scale)
    raw_env.motor_tau = float(config.MOTOR_TAU if motor_tau is None else motor_tau)


def compute_steady_state_altitude(positions, times, steady_start_time=5.0):
    """
    돌풍(3.0~3.8s) 종료 및 과도 응답 이후 정상상태 고도(z_ss) 산출.
    조기 추락(5.0s 이전 종료) 시 마지막 20% 구간 평균을 사용.
    """
    if len(positions) == 0:
        return 0.0
    steady_idx = np.where(times >= steady_start_time)[0]
    if len(steady_idx) > 0:
        return float(np.mean(positions[steady_idx, 2]))
    tail_start = max(0, int(len(positions) * 0.8))
    return float(np.mean(positions[tail_start:, 2]))


def fmt_mean_std(mean_val, std_val, digits=3, is_best=False):
    val_str = f"{mean_val:.{digits}f} \\pm {std_val:.{digits}f}"
    return f"$\\mathbf{{{val_str}}}$" if is_best else f"${val_str}$"


def fmt_scalar(val, digits=5, suffix="", is_best=False):
    val_str = f"{val:.{digits}f}{suffix}"
    if is_best:
        return f"\\textbf{{{val_str}}}"
    return val_str


# -------------------------------------------------------------
# 1. 3자 제어기 (PID vs Vanilla vs DR-PPO) 풍속별 벤치마크
# -------------------------------------------------------------
def evaluate_3way_benchmark(episodes=15):
    print("\n[1/4] 3자 제어기 풍속별 성능 평가 수행 중...")
    v_model, _ = load_model_safe(
        ["./models/best_model/best_model.zip", "./models/ppo_quadrotor_final.zip"]
    )
    dr_model, _ = load_model_safe(
        ["./models/dr_best_model/best_model.zip", "./models/dr_model/ppo_dr_final.zip"]
    )

    if v_model is None or dr_model is None:
        print("[경고] Vanilla 또는 DR-PPO 가중치가 없어 3자 비교 평가를 건너뜁니다.")
        return None

    speeds = [2.0, 5.0, 8.0]
    models = {"PID": None, "Vanilla PPO": v_model, "DR-PPO v1": dr_model}
    v2_model = load_v2_model()
    if v2_model is not None:
        models["DR-PPO v2 (Ours)"] = v2_model
    evaluator = PerformanceEvaluator(dt=config.DT)
    results = {m: {} for m in models}

    for w in speeds:
        config.STEP_GUST_MAGNITUDE = np.array([w, 0.0, 0.0], dtype=np.float32)
        for m_name, model in models.items():
            if m_name == "DR-PPO v2 (Ours)":
                raw_env, env = make_v2_eval_env()
            else:
                raw_env = QuadrotorEnv(enable_dr=False)
                env = HistoryBufferWrapper(raw_env, history_length=config.HISTORY_LENGTH)
            pid = CascadedPIDController(dt=config.DT) if m_name == "PID" else None

            rmses, max_disps, survivals, settlings = [], [], [], []

            for ep in range(episodes):
                obs, _ = env.reset(seed=5000 + ep)
                if pid:
                    pid.reset()
                ep_pos = []
                step, done = 0, False

                while step < config.MAX_STEPS and not done:
                    if m_name == "PID":
                        act = pid.compute_action(raw_env.state)
                    else:
                        act, _ = model.predict(obs, deterministic=True)
                    ep_pos.append(raw_env.state["pos"].copy())
                    obs, _, term, trunc, _ = env.step(act)
                    step += 1
                    done = term or trunc

                ep_pos = np.array(ep_pos)
                times = np.arange(len(ep_pos)) * config.DT
                survived = step >= config.MAX_STEPS

                rmses.append(evaluator.compute_rmse(ep_pos))
                max_disps.append(evaluator.compute_max_displacement(ep_pos, times))
                survivals.append(survived)
                s_time = evaluator.compute_settling_time(ep_pos, times)
                settlings.append(s_time if s_time is not None else 6.2)

            results[m_name][w] = {
                "rmse": (float(np.mean(rmses)), float(np.std(rmses))),
                "disp": (float(np.mean(max_disps)), float(np.std(max_disps))),
                "surv": float(np.mean(survivals) * 100.0),
                "settling": (float(np.mean(settlings)), float(np.std(settlings))),
            }

    # 풍속 민감도(2.0 -> 8.0 m/s 증가율) 콘솔 요약 출력
    print("  >> [풍속 민감도 요약: 2.0 m/s -> 8.0 m/s 증가율]")
    for m_name in [m for m in results if m != "PID"]:
        r2, r8 = results[m_name][2.0]["rmse"][0], results[m_name][8.0]["rmse"][0]
        d2, d8 = results[m_name][2.0]["disp"][0], results[m_name][8.0]["disp"][0]
        r_inc = ((r8 - r2) / r2 * 100.0) if r2 > 0 else 0.0
        d_inc = ((d8 - d2) / d2 * 100.0) if d2 > 0 else 0.0
        print(
            f"     - {m_name:<14}: RMSE {r2:.3f} -> {r8:.3f} m ({r_inc:+.1f}%) | "
            f"Max Disp {d2:.3f} -> {d8:.3f} m ({d_inc:+.1f}%)"
        )

    return results


def format_latex_table_3way(data):
    if not data:
        return "% [Table 1 생략: 모델 가중치 미존재]\n"

    tex = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{정량적 비행 성능 벤치마크: 외란 풍속별 위치 추적 오차 및 안정성 비교}",
        r"\label{tab:benchmark_3way}",
        r"\begin{tabular}{llcccc}",
        r"\toprule",
        r"\textbf{풍속 ($v_w$)} & \textbf{제어기 (Controller)} & \textbf{위치 RMSE (m)} $\downarrow$ & \textbf{최대 밀림 ($e_{\max}$) (m)} $\downarrow$ & \textbf{정착 시간 ($T_s$) (s)} $\downarrow$ & \textbf{생존율 (\%)} $\uparrow$ \\",
        r"\midrule",
    ]

    speeds = [2.0, 5.0, 8.0]
    ctrl_names = list(data.keys())

    for w in speeds:
        best_rmse = min(data[m][w]["rmse"][0] for m in ctrl_names)
        best_disp = min(data[m][w]["disp"][0] for m in ctrl_names)
        best_settle = min(data[m][w]["settling"][0] for m in ctrl_names)
        best_surv = max(data[m][w]["surv"] for m in ctrl_names)

        tex.append(f"\\multirow{{{len(ctrl_names)}}}{{*}}{{{w:.1f} m/s}}")
        for m_name in ctrl_names:
            d = data[m_name][w]
            rmse_str = fmt_mean_std(
                d["rmse"][0], d["rmse"][1], 3, np.isclose(d["rmse"][0], best_rmse)
            )
            disp_str = fmt_mean_std(
                d["disp"][0], d["disp"][1], 3, np.isclose(d["disp"][0], best_disp)
            )
            settle_str = fmt_mean_std(
                d["settling"][0],
                d["settling"][1],
                2,
                np.isclose(d["settling"][0], best_settle),
            )
            surv_str = fmt_scalar(
                d["surv"], 1, r"\%", np.isclose(d["surv"], best_surv)
            )
            tex.append(
                f" & {m_name:<16} & {rmse_str} & {disp_str} & {settle_str} & {surv_str} \\\\"
            )
        if w != speeds[-1]:
            tex.append(r"\cmidrule{1-6}")

    tex.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    return "\n".join(tex)


# -------------------------------------------------------------
# 2. 극한 스트레스 환경 벤치마크 (Mass +30%, Delay 50ms, Gust 4.0m/s)
# -------------------------------------------------------------
def evaluate_stress_benchmark(episodes=15, stress_gust=4.0):
    print(
        f"[2/4] 극한 스트레스 조건(Mass +30%, Lag 50ms, Gust {stress_gust:.1f} m/s) 평가 수행 중..."
    )
    v_model, _ = load_model_safe(
        ["./models/best_model/best_model.zip", "./models/ppo_quadrotor_final.zip"]
    )
    dr_model, _ = load_model_safe(
        ["./models/dr_best_model/best_model.zip", "./models/dr_model/ppo_dr_final.zip"]
    )

    if v_model is None or dr_model is None:
        print("[경고] Vanilla 또는 DR-PPO 가중치가 없어 스트레스 평가를 건너뜁니다.")
        return None

    models = {"Vanilla PPO": v_model, "DR-PPO v1": dr_model}
    v2_model = load_v2_model()
    if v2_model is not None:
        models["DR-PPO v2 (Ours)"] = v2_model
    evaluator = PerformanceEvaluator(dt=config.DT)
    results = {}

    config.STEP_GUST_MAGNITUDE = np.array([stress_gust, 0.0, 0.0], dtype=np.float32)

    for m_name, model in models.items():
        if m_name == "DR-PPO v2 (Ours)":
            raw_env, env = make_v2_eval_env()
        else:
            raw_env = QuadrotorEnv(enable_dr=False)
            env = HistoryBufferWrapper(raw_env, history_length=config.HISTORY_LENGTH)

        z_ss_list, z_err_list = [], []
        rmses, disps, jitters, survivals = [], [], [], []

        for ep in range(episodes):
            obs, _ = env.reset(seed=6000 + ep)
            # [핵심 수정] env.reset() 직후 매 에피소드마다 스트레스 물리 조건 강제 주입
            apply_physical_params(raw_env, mass_scale=1.30, motor_tau=0.050)

            ep_pos, ep_act = [], []
            step, done = 0, False

            while step < config.MAX_STEPS and not done:
                act, _ = model.predict(obs, deterministic=True)
                ep_pos.append(raw_env.state["pos"].copy())
                obs, _, term, trunc, _ = env.step(act)
                ep_act.append(applied_action(raw_env, act))  # 모터에 실제 인가된 명령
                step += 1
                done = term or trunc

            ep_pos = np.array(ep_pos)
            ep_act = np.array(ep_act)
            times = np.arange(len(ep_pos)) * config.DT

            z_ss = compute_steady_state_altitude(ep_pos, times, steady_start_time=5.0)
            z_ss_list.append(z_ss)
            z_err_list.append(abs(TARGET_ALTITUDE - z_ss))

            rmses.append(evaluator.compute_rmse(ep_pos))
            disps.append(evaluator.compute_max_displacement(ep_pos, times))
            jitters.append(evaluator.compute_jitter(ep_act))
            survivals.append(step >= config.MAX_STEPS)

        results[m_name] = {
            "z_ss": (float(np.mean(z_ss_list)), float(np.std(z_ss_list))),
            "z_err": (float(np.mean(z_err_list)), float(np.std(z_err_list))),
            "rmse": (float(np.mean(rmses)), float(np.std(rmses))),
            "disp": (float(np.mean(disps)), float(np.std(disps))),
            "jitter": (float(np.mean(jitters)), float(np.std(jitters))),
            "surv": float(np.mean(survivals) * 100.0),
        }

    # 콘솔 상세 요약 출력 (논문 <표 7> 및 본문 대조용)
    v_res = results["Vanilla PPO"]
    d_res = results["DR-PPO v1"]
    z_err_red = (
        (v_res["z_err"][0] - d_res["z_err"][0]) / v_res["z_err"][0] * 100.0
        if v_res["z_err"][0] > 0
        else 0.0
    )
    print(f"  >> [스트레스 테스트 요약 (N={episodes}, Gust={stress_gust:.1f} m/s)]")
    for m_name in results:
        r = results[m_name]
        print(
            f"     - {m_name:<14}: z_ss={r['z_ss'][0]:.3f}±{r['z_ss'][1]:.3f} m | "
            f"e_z={r['z_err'][0]:.3f}±{r['z_err'][1]:.3f} m | "
            f"RMSE={r['rmse'][0]:.3f}±{r['rmse'][1]:.3f} m | "
            f"MaxDisp={r['disp'][0]:.3f} m | Jitter={r['jitter'][0]:.5f} | Surv={r['surv']:.1f}%"
        )
    print(f"     - 고도 오차(e_z) 감소율 (DR v1 vs Vanilla): {z_err_red:+.1f}%")
    if "DR-PPO v2 (Ours)" in results and v_res["z_err"][0] > 0:
        v2_red = (v_res["z_err"][0] - results["DR-PPO v2 (Ours)"]["z_err"][0]) / v_res["z_err"][0] * 100.0
        print(f"     - 고도 오차(e_z) 감소율 (DR v2 vs Vanilla): {v2_red:+.1f}%")

    return results, stress_gust


def format_latex_table_stress(result_tuple):
    if not result_tuple:
        return "% [Table 2 생략: 모델 가중치 미존재]\n"

    data, stress_gust = result_tuple
    ctrl_names = list(data.keys())

    best_z_err = min(data[m]["z_err"][0] for m in ctrl_names)
    best_rmse = min(data[m]["rmse"][0] for m in ctrl_names)
    best_disp = min(data[m]["disp"][0] for m in ctrl_names)
    best_jitter = min(data[m]["jitter"][0] for m in ctrl_names)
    best_surv = max(data[m]["surv"] for m in ctrl_names)

    tex = [
        r"\begin{table*}[htbp]",
        r"\centering",
        f"\\caption{{극한 파라미터 변동 환경(질량 $+30\\%$, 모터 지연 $50\\,\\text{{ms}}$, 돌풍 ${stress_gust:.1f}\\,\\text{{m/s}}$) 강인성 평가}}",
        r"\label{tab:stress_benchmark}",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"\textbf{제어기} & \textbf{정상상태 고도 ($z_{\text{ss}}$) (m)} & \textbf{고도 오차 ($e_z$) (m)} $\downarrow$ & \textbf{위치 RMSE (m)} $\downarrow$ & \textbf{최대 밀림 (m)} $\downarrow$ & \textbf{제어 진동 (Jitter)} $\downarrow$ & \textbf{생존율 (\%)} $\uparrow$ \\",
        r"\midrule",
    ]

    for m_name in ctrl_names:
        d = data[m_name]
        z_ss_str = fmt_mean_std(
            d["z_ss"][0], d["z_ss"][1], 3, np.isclose(d["z_err"][0], best_z_err)
        )
        z_err_str = fmt_mean_std(
            d["z_err"][0], d["z_err"][1], 3, np.isclose(d["z_err"][0], best_z_err)
        )
        rmse_str = fmt_mean_std(
            d["rmse"][0], d["rmse"][1], 3, np.isclose(d["rmse"][0], best_rmse)
        )
        disp_str = fmt_mean_std(
            d["disp"][0], d["disp"][1], 3, np.isclose(d["disp"][0], best_disp)
        )
        jit_str = fmt_scalar(
            d["jitter"][0], 5, "", np.isclose(d["jitter"][0], best_jitter)
        )
        surv_str = fmt_scalar(
            d["surv"], 1, r"\%", np.isclose(d["surv"], best_surv)
        )
        tex.append(
            f"{m_name:<16} & {z_ss_str} & {z_err_str} & {rmse_str} & {disp_str} & {jit_str} & {surv_str} \\\\"
        )

    tex.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    return "\n".join(tex)


# -------------------------------------------------------------
# 3. 과거 관찰 이력 크기(K) 소거 실험
# -------------------------------------------------------------
def evaluate_history_ablation(episodes=15):
    print("[3/4] 과거 관찰 이력 길이(K=0, 2, 4) 소거 실험 평가 수행 중...")
    k_list = [0, 2, 4]
    evaluator = PerformanceEvaluator(dt=config.DT)
    results = {}
    config.STEP_GUST_MAGNITUDE = np.array([6.0, 0.0, 0.0], dtype=np.float32)

    for k in k_list:
        model_path = f"./models/ablation/ppo_k{k}.zip"
        if not os.path.exists(model_path):
            if k == 4 and os.path.exists("./models/dr_best_model/best_model.zip"):
                model_path = "./models/dr_best_model/best_model.zip"
            else:
                continue

        model = PPO.load(model_path)
        raw_env = QuadrotorEnv(enable_dr=False)
        env = HistoryBufferWrapper(raw_env, history_length=k)

        rmses, disps, settlings, jitters = [], [], [], []

        for ep in range(episodes):
            obs, _ = env.reset(seed=7000 + ep)
            ep_pos, ep_act = [], []
            step, done = 0, False

            while step < config.MAX_STEPS and not done:
                act, _ = model.predict(obs, deterministic=True)
                ep_pos.append(raw_env.state["pos"].copy())
                ep_act.append(act.copy())
                obs, _, term, trunc, _ = env.step(act)
                step += 1
                done = term or trunc

            ep_pos = np.array(ep_pos)
            ep_act = np.array(ep_act)
            times = np.arange(len(ep_pos)) * config.DT

            rmses.append(evaluator.compute_rmse(ep_pos))
            disps.append(evaluator.compute_max_displacement(ep_pos, times))
            s_time = evaluator.compute_settling_time(ep_pos, times)
            settlings.append(s_time if s_time is not None else 6.2)
            jitters.append(evaluator.compute_jitter(ep_act))

        results[k] = {
            "dim": 18 * (k + 1),
            "rmse": (float(np.mean(rmses)), float(np.std(rmses))),
            "disp": (float(np.mean(disps)), float(np.std(disps))),
            "settling": (float(np.mean(settlings)), float(np.std(settlings))),
            "jitter": (float(np.mean(jitters)), float(np.std(jitters))),
        }
    return results


def format_latex_table_history(data):
    if not data:
        return "% [Table 3 생략: K별 소거 모델 가중치 미존재]\n"

    keys = sorted(data.keys())
    best_rmse = min(data[k]["rmse"][0] for k in keys)
    best_disp = min(data[k]["disp"][0] for k in keys)
    best_settle = min(data[k]["settling"][0] for k in keys)
    best_jitter = min(data[k]["jitter"][0] for k in keys)

    tex = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{과거 관찰 이력 크기($K$)에 따른 소거 실험 ($6.0\,\text{m/s}$ 돌풍 환경)}",
        r"\label{tab:ablation_history}",
        r"\begin{tabular}{cccccc}",
        r"\toprule",
        r"\textbf{버퍼 길이 ($K$)} & \textbf{관찰 차원} & \textbf{위치 RMSE (m)} $\downarrow$ & \textbf{최대 밀림 (m)} $\downarrow$ & \textbf{정착 시간 ($T_s$) (s)} $\downarrow$ & \textbf{Jitter} $\downarrow$ \\",
        r"\midrule",
    ]

    for k in keys:
        d = data[k]
        if k == 0:
            k_str = "$K=0$ (Markovian)"
        elif k == 4:
            k_str = "$K=4$ (Ours)"
        else:
            k_str = f"$K={k}$"

        rmse_str = fmt_mean_std(
            d["rmse"][0], d["rmse"][1], 3, np.isclose(d["rmse"][0], best_rmse)
        )
        disp_str = fmt_mean_std(
            d["disp"][0], d["disp"][1], 3, np.isclose(d["disp"][0], best_disp)
        )
        set_str = fmt_mean_std(
            d["settling"][0],
            d["settling"][1],
            2,
            np.isclose(d["settling"][0], best_settle),
        )
        jit_str = fmt_scalar(
            d["jitter"][0], 5, "", np.isclose(d["jitter"][0], best_jitter)
        )

        tex.append(
            f"{k_str:<20} & {d['dim']} & {rmse_str} & {disp_str} & {set_str} & {jit_str} \\\\"
        )

    tex.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(tex)


# -------------------------------------------------------------
# 4. 도메인 무작위화 구성 요소 소거 실험
# -------------------------------------------------------------
def evaluate_dr_ablation(episodes=15, stress_gust=4.0):
    print(
        f"[4/4] 도메인 무작위화 파라미터 소거 실험 평가 수행 중 (Gust {stress_gust:.1f} m/s)..."
    )
    variants = {
        "Full DR (Mass + Tau)": "./models/dr_best_model/best_model.zip",
        "No Mass DR (Tau Only)": "./models/ablation_dr/ppo_no_mass_dr.zip",
        "No Tau DR (Mass Only)": "./models/ablation_dr/ppo_no_tau_dr.zip",
        "Vanilla (No DR)": "./models/best_model/best_model.zip",
    }

    evaluator = PerformanceEvaluator(dt=config.DT)
    results = {}
    config.STEP_GUST_MAGNITUDE = np.array([stress_gust, 0.0, 0.0], dtype=np.float32)

    for label, path in variants.items():
        if not os.path.exists(path):
            continue
        model = PPO.load(path)
        raw_env = QuadrotorEnv(enable_dr=False)
        env = HistoryBufferWrapper(raw_env, history_length=config.HISTORY_LENGTH)

        # 1. 질량 스트레스 (+30%, 공칭 지연)
        m_rmses, m_z_ss = [], []
        for ep in range(episodes):
            obs, _ = env.reset(seed=8000 + ep)
            apply_physical_params(raw_env, mass_scale=1.30, motor_tau=config.MOTOR_TAU)

            ep_pos, step, done = [], 0, False
            while step < config.MAX_STEPS and not done:
                act, _ = model.predict(obs, deterministic=True)
                ep_pos.append(raw_env.state["pos"].copy())
                obs, _, term, trunc, _ = env.step(act)
                step += 1
                done = term or trunc

            ep_pos = np.array(ep_pos)
            times = np.arange(len(ep_pos)) * config.DT
            m_rmses.append(evaluator.compute_rmse(ep_pos))
            m_z_ss.append(compute_steady_state_altitude(ep_pos, times))

        # 2. 지연 스트레스 (공칭 질량, 50ms 지연)
        l_rmses = []
        for ep in range(episodes):
            obs, _ = env.reset(seed=8100 + ep)
            apply_physical_params(raw_env, mass_scale=1.0, motor_tau=0.050)

            ep_pos, step, done = [], 0, False
            while step < config.MAX_STEPS and not done:
                act, _ = model.predict(obs, deterministic=True)
                ep_pos.append(raw_env.state["pos"].copy())
                obs, _, term, trunc, _ = env.step(act)
                step += 1
                done = term or trunc

            l_rmses.append(evaluator.compute_rmse(np.array(ep_pos)))

        # 3. 복합 스트레스 (+30% 질량 + 50ms 지연)
        comb_rmses, comb_z_ss, survivals = [], [], []
        for ep in range(episodes):
            obs, _ = env.reset(seed=8200 + ep)
            apply_physical_params(raw_env, mass_scale=1.30, motor_tau=0.050)

            ep_pos, step, done = [], 0, False
            while step < config.MAX_STEPS and not done:
                act, _ = model.predict(obs, deterministic=True)
                ep_pos.append(raw_env.state["pos"].copy())
                obs, _, term, trunc, _ = env.step(act)
                step += 1
                done = term or trunc

            ep_pos = np.array(ep_pos)
            times = np.arange(len(ep_pos)) * config.DT
            comb_rmses.append(evaluator.compute_rmse(ep_pos))
            comb_z_ss.append(compute_steady_state_altitude(ep_pos, times))
            survivals.append(step >= config.MAX_STEPS)

        results[label] = {
            "mass_rmse": (float(np.mean(m_rmses)), float(np.std(m_rmses))),
            "mass_z_ss": (float(np.mean(m_z_ss)), float(np.std(m_z_ss))),
            "lag_rmse": (float(np.mean(l_rmses)), float(np.std(l_rmses))),
            "comb_rmse": (float(np.mean(comb_rmses)), float(np.std(comb_rmses))),
            "comb_z_ss": (float(np.mean(comb_z_ss)), float(np.std(comb_z_ss))),
            "comb_surv": float(np.mean(survivals) * 100.0),
        }

    return results


def format_latex_table_dr(data):
    if not data:
        return "% [Table 4 생략: DR 소거 모델 가중치 미존재]\n"

    order = [
        "Full DR (Mass + Tau)",
        "No Mass DR (Tau Only)",
        "No Tau DR (Mass Only)",
        "Vanilla (No DR)",
    ]
    present = [k for k in order if k in data]

    best_mass = min(data[k]["mass_rmse"][0] for k in present)
    best_lag = min(data[k]["lag_rmse"][0] for k in present)
    best_comb = min(data[k]["comb_rmse"][0] for k in present)
    best_comb_z_err = min(abs(TARGET_ALTITUDE - data[k]["comb_z_ss"][0]) for k in present)
    best_surv = max(data[k]["comb_surv"] for k in present)

    tex = [
        r"\begin{table*}[htbp]",
        r"\centering",
        r"\caption{도메인 무작위화 구성 파라미터 소거 실험 (질량 $+30\%$, 지연 $50\,\text{ms}$)}",
        r"\label{tab:ablation_dr}",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"\textbf{학습 구성 (Ablation Variant)} & \textbf{질량 RMSE (m)} $\downarrow$ & \textbf{지연 RMSE (m)} $\downarrow$ & \textbf{복합 RMSE (m)} $\downarrow$ & \textbf{복합 고도 ($z_{\text{ss}}$) (m)} & \textbf{생존율 (\%)} $\uparrow$ \\",
        r"\midrule",
    ]

    for label in present:
        d = data[label]
        disp_label = f"{label} (Ours)" if "Full DR" in label else label
        m_str = fmt_mean_std(
            d["mass_rmse"][0],
            d["mass_rmse"][1],
            3,
            np.isclose(d["mass_rmse"][0], best_mass),
        )
        l_str = fmt_mean_std(
            d["lag_rmse"][0],
            d["lag_rmse"][1],
            3,
            np.isclose(d["lag_rmse"][0], best_lag),
        )
        c_str = fmt_mean_std(
            d["comb_rmse"][0],
            d["comb_rmse"][1],
            3,
            np.isclose(d["comb_rmse"][0], best_comb),
        )
        cz_err = abs(TARGET_ALTITUDE - d["comb_z_ss"][0])
        cz_str = fmt_mean_std(
            d["comb_z_ss"][0],
            d["comb_z_ss"][1],
            3,
            np.isclose(cz_err, best_comb_z_err),
        )
        s_str = fmt_scalar(
            d["comb_surv"], 1, r"\%", np.isclose(d["comb_surv"], best_surv)
        )

        tex.append(
            f"{disp_label:<28} & {m_str} & {l_str} & {c_str} & {cz_str} & {s_str} \\\\"
        )

    tex.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    return "\n".join(tex)


# -------------------------------------------------------------
# 메인 함수: 실행 및 통합 LaTeX 파일 생성
# -------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--episodes", type=int, default=15, help="표 생성을 위한 반복 평가 횟수"
    )
    parser.add_argument(
        "--stress-gust",
        type=float,
        default=4.0,
        help="스트레스 테스트 및 DR 소거 실험에 인가할 계단형 돌풍 풍속 (m/s)",
    )
    args = parser.parse_args()

    orig_gust = config.STEP_GUST_MAGNITUDE.copy()

    print("=" * 72)
    print(
        f"논문 삽입용 LaTeX 표 자동 생성 파이프라인 가동 (episodes={args.episodes}, stress_gust={args.stress_gust} m/s)"
    )
    print("=" * 72)

    try:
        t1_data = evaluate_3way_benchmark(episodes=args.episodes)
        t2_data = evaluate_stress_benchmark(
            episodes=args.episodes, stress_gust=args.stress_gust
        )
        t3_data = evaluate_history_ablation(episodes=args.episodes)
        t4_data = evaluate_dr_ablation(
            episodes=args.episodes, stress_gust=args.stress_gust
        )
    finally:
        config.STEP_GUST_MAGNITUDE = orig_gust

    tex_content = [
        "% ===========================================================",
        "% 학부 졸업논문 4대 핵심 실험 결과 LaTeX 표 (자동 생성본)",
        "% 필요 패키지: \\usepackage{booktabs}, \\usepackage{multirow}",
        "% ===========================================================\n",
        format_latex_table_3way(t1_data),
        "\n",
        format_latex_table_stress(t2_data),
        "\n",
        format_latex_table_history(t3_data),
        "\n",
        format_latex_table_dr(t4_data),
    ]
    full_tex = "\n".join(tex_content)

    os.makedirs(os.path.dirname(OUTPUT_TEX_PATH), exist_ok=True)
    with open(OUTPUT_TEX_PATH, "w", encoding="utf-8") as f:
        f.write(full_tex)

    print("\n" + "=" * 72)
    print(f"[성공] LaTeX 표 코드가 저장되었습니다: {OUTPUT_TEX_PATH}")
    print("=" * 72)
    print("\n--- [생성된 LaTeX 코드 콘솔 출력] ---\n")
    print(full_tex)


if __name__ == "__main__":
    main()