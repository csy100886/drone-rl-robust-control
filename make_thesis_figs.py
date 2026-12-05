# make_thesis_figs.py — 논문용 그림 생성 (PID / Vanilla PPO / DR-PPO v1 / DR-PPO v2)
import os, json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import config, optuna
from stable_baselines3 import PPO
from envs.quadrotor_env import QuadrotorEnv
from envs.quadrotor_env_v2 import QuadrotorEnvV2
from envs.wrappers import HistoryBufferWrapper
from baselines.pid_controller import CascadedPIDController
OUT = './results/thesis_figures/'; os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
C = {'pid': ('#2a9d8f', 'Cascaded PID'), 'vanilla': ('#e76f51', 'Vanilla PPO'),
     'dr': ('#457b9d', 'DR-PPO v1'), 'v2': ('#1d3557', 'DR-PPO v2')}
M = {'vanilla': PPO.load('models/best_model/best_model.zip', device='cpu'),
     'dr': PPO.load('models/dr_best_model/best_model.zip', device='cpu'),
     'v2': PPO.load('models/v2/dr_ppo_v2.zip', device='cpu')}

def traj(k, gust, seed, mass=1.0, inertia=1.0, tau=0.02, model=None, alpha=0.3):
    config.STEP_GUST_MAGNITUDE = np.array([gust, 0, 0], dtype=np.float32)
    raw = QuadrotorEnvV2(act_alpha=alpha) if k in ('v2', 'v2raw') else QuadrotorEnv()
    env = HistoryBufferWrapper(raw, 4); o, _ = env.reset(seed=seed)
    raw.mass = config.MASS * mass; raw.I = np.array([config.I_XX, config.I_YY, config.I_ZZ], np.float32) * inertia; raw.motor_tau = tau
    pid = CascadedPIDController() if k == 'pid' else None; m = model or M.get(k)
    P, A = [], []
    for _ in range(500):
        a = pid.compute_action(raw.state) if pid else m.predict(o, deterministic=True)[0]
        P.append(raw.state['pos'].copy()); o, _, te, tr, _ = env.step(a)
        A.append(raw.cmd.copy() if hasattr(raw, 'cmd') else np.array(a))
        if te: break
    return np.arange(len(P)) * 0.02, np.array(P), np.array(A), not te

# 그림 1: 시스템 구조
fig, ax = plt.subplots(figsize=(10, 3.4)); ax.axis('off'); ax.set_xlim(0, 10); ax.set_ylim(0, 3.4)
def box(x, y, w, h, t, fc='#eef3f8'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.03', fc=fc, ec='#1d3557', lw=1.2))
    ax.text(x + w / 2, y + h / 2, t, ha='center', va='center', fontsize=9)
def arr(x1, y1, x2, y2): ax.annotate('', (x2, y2), (x1, y1), arrowprops=dict(arrowstyle='->', lw=1.2, color='#333'))
box(0.1, 1.9, 1.7, 1.0, 'State + integral\n+ previous action\n$o_k$ (25)')
box(2.2, 1.9, 1.5, 1.0, 'History buffer\n$H_k$ (5 frames,\n125)')
box(4.1, 1.9, 1.6, 1.0, 'PPO policy\nMLP 256-256-128\n$a_k\\in[-1,1]^4$')
box(6.1, 1.9, 1.6, 1.0, 'Low-pass filter\n$\\alpha=0.3$\n$u_k$')
box(8.1, 1.9, 1.8, 1.0, 'Motor lag $\\tau_m$\n$f_i$ (4 motors)')
box(5.0, 0.2, 3.0, 1.0, '6-DoF rigid-body dynamics\n+ OU turbulence + step gust + drag', fc='#fdf0e6')
box(0.9, 0.2, 3.0, 1.0, 'Domain randomization (per episode)\n$m, I, \\tau_m, c_d$, gust', fc='#fdf0e6')
for a in [(1.8, 2.4, 2.2, 2.4), (3.7, 2.4, 4.1, 2.4), (5.7, 2.4, 6.1, 2.4), (7.7, 2.4, 8.1, 2.4), (9.0, 1.9, 8.0, 0.9), (5.0, 0.7, 1.0, 1.9), (3.9, 0.7, 5.0, 0.7)]: arr(*a)
plt.tight_layout(); plt.savefig(OUT + 'fig1_system.png', dpi=220); plt.close()

# 그림 2: TPE
optuna.logging.set_verbosity(optuna.logging.WARNING)
st = optuna.load_study(study_name='quadrotor_reward_tuning', storage='sqlite:///results/optuna_study.db')
v = [t.value for t in st.trials]; sv = [t.user_attrs['survival_rate'] for t in st.trials]
fig, ax = plt.subplots(figsize=(9, 3.4))
ax.bar(range(len(v)), v, color=['#1d3557' if s > 0 else '#bbbbbb' for s in sv]); ax.plot(range(len(v)), np.minimum.accumulate(v), color='#e76f51', marker='o', lw=2, label='Best so far')
ax.set_ylim(4, 6.5); ax.set_xlabel('Trial'); ax.set_ylabel('Composite cost C'); ax.set_xticks(range(len(v))); ax.legend(frameon=False)
ax.set_title('TPE reward-weight search (dark bars: survival > 0% at 6 m/s)')
plt.tight_layout(); plt.savefig(OUT + 'fig2_tpe.png', dpi=220); plt.close()

# 그림 3: 돌풍
r1 = json.load(open('results/thesis_eval.json')); r2 = json.load(open('results/v2_final_n30.json'))['models/v2/dr_ppo_v2.zip']
ws = ['0.0', '2.0', '5.0', '8.0']; x = [float(w) for w in ws]
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for k, (c, l) in C.items():
    src = (lambda w: r2['wind'][w]) if k == 'v2' else (lambda w, k=k: r1['wind'][w]['pid_tuned' if k == 'pid' else k])
    ax[0].errorbar(x, [src(w)['max_disp'][0] for w in ws], yerr=[src(w)['max_disp'][1] for w in ws], marker='o', color=c, label=l, capsize=3, lw=2)
ax[0].set_xlabel('Step gust speed (m/s)'); ax[0].set_ylabel('Max displacement (m)'); ax[0].set_xticks(x); ax[0].legend(frameon=False); ax[0].set_title('(a) Max displacement (mean ± std, n=30)')
for k, (c, l) in C.items():
    t, P, _, _ = traj(k, 8.0, 3000); ax[1].plot(t, P[:, 0], color=c, label=l, lw=1.8)
ax[1].axvspan(3, 3.8, color='gray', alpha=.2, label='8 m/s gust'); ax[1].axhline(0, color='k', lw=.6)
ax[1].set_xlabel('Time (s)'); ax[1].set_ylabel('x position (m)'); ax[1].legend(frameon=False, fontsize=9); ax[1].set_title('(b) x response, 8 m/s gust')
plt.tight_layout(); plt.savefig(OUT + 'fig3_gust.png', dpi=220); plt.close()

# 그림 4: 스트레스
fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
for k, (c, l) in C.items():
    t, P, A, _ = traj(k, 4.0, 1000, mass=1.3, inertia=1.3, tau=0.05)
    ax[0].plot(t, P[:, 2], color=c, label=l, lw=1.8); ax[1].plot(t, A[:, 0], color=c, label=l, lw=1)
for a in ax: a.axvspan(3, 3.8, color='gray', alpha=.2)
ax[0].axhline(1.0, color='k', ls=':', lw=1, label='Target 1.0 m'); ax[0].set_ylabel('Altitude z (m)'); ax[0].legend(frameon=False, ncol=5, fontsize=9)
ax[0].set_title('Mass 42.9 g (+30%), inertia +30%, motor time constant 50 ms, 4 m/s gust')
ax[1].set_ylabel('Motor 1 command'); ax[1].set_xlabel('Time (s)')
plt.tight_layout(); plt.savefig(OUT + 'fig4_stress.png', dpi=220); plt.close()

# 그림 5: 질량 배율 스윕
ms = [1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6]; sweep = {}
fig, ax = plt.subplots(figsize=(8, 3.8))
ax.axvspan(0.8, 1.2, color='#dfe8f0', label='DR training range')
for k, (c, l) in C.items():
    zs, ok = [], []
    for mfac in ms:
        z = []; s = []
        for i in range(10):
            t, P, _, surv = traj(k, 4.0, 1000 + i, mass=mfac, inertia=mfac, tau=0.02)
            z.append(P[t >= 5.0, 2].mean() if surv else np.nan); s.append(surv)
        zs.append(np.nanmean(z) if any(s) else np.nan); ok.append(np.mean(s) * 100)
    sweep[k] = {'z': zs, 'surv': ok}
    ax.plot(ms, zs, marker='o', color=c, label=l, lw=2)
ax.axhline(1.0, color='k', ls=':', lw=1); ax.set_xlim(0.95, 1.65)
ax.set_xlabel('Mass and inertia scale (x nominal)'); ax.set_ylabel('Steady-state altitude (m)'); ax.legend(frameon=False, fontsize=9, loc='lower left')
ax.set_title('Steady-state altitude vs. mass (4 m/s gust, n=10; missing = all crashed)')
plt.tight_layout(); plt.savefig(OUT + 'fig5_mass_sweep.png', dpi=220); plt.close()
json.dump({'mass': ms, **sweep}, open('results/mass_sweep.json', 'w'), indent=1, default=float)

# 그림 6: 행동 필터 유무
nof = PPO.load('models/v2/b_s0/final.zip', device='cpu') if os.path.exists('models/v2/b_s0/final.zip') else None
if nof is not None:
    fig, ax = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
    for lab, m, al, c in [('Without filter (alpha=1.0)', nof, 1.0, '#e76f51'), ('With filter (alpha=0.3)', M['v2'], 0.3, '#1d3557')]:
        t, P, A, _ = traj('v2', 0.0, 3000, model=m, alpha=al)
        ax[0].plot(t, P[:, 2], color=c, label=lab, lw=1.6); ax[1].plot(t, A[:, 0], color=c, label=lab, lw=1)
    ax[0].axhline(1.0, color='k', ls=':', lw=1); ax[0].set_ylabel('Altitude z (m)'); ax[0].legend(frameon=False, fontsize=9)
    ax[0].set_title('Nominal hover without gust: effect of the action low-pass filter')
    ax[1].set_ylabel('Motor 1 command'); ax[1].set_xlabel('Time (s)')
    plt.tight_layout(); plt.savefig(OUT + 'fig6_filter.png', dpi=220); plt.close()
print('ok')
