import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import config, optuna
from stable_baselines3 import PPO
from envs.quadrotor_env import QuadrotorEnv
from envs.wrappers import HistoryBufferWrapper
from baselines.pid_controller import CascadedPIDController
r=json.load(open('results/thesis_eval.json'))
OUT='./results/thesis_figures/'; import os; os.makedirs(OUT, exist_ok=True)
C={'pid_tuned':('#2a9d8f','Cascaded PID'),'vanilla':('#e76f51','Vanilla PPO'),'dr':('#264653','DR-PPO')}
M={'vanilla':PPO.load('models/best_model/best_model.zip',device='cpu'),'dr':PPO.load('models/dr_best_model/best_model.zip',device='cpu')}
def traj(k,gust,seed,stress=None):
    config.STEP_GUST_MAGNITUDE=np.array([gust,0,0],dtype=np.float32)
    raw=QuadrotorEnv(); env=HistoryBufferWrapper(raw,4); o,_=env.reset(seed=seed)
    if stress: raw.mass=config.MASS*1.3; raw.I=raw.I*1.3; raw.motor_tau=0.05
    pid=CascadedPIDController() if k=='pid_tuned' else None; P=[];A=[]
    for i in range(500):
        a=pid.compute_action(raw.state) if pid else M[k].predict(o,deterministic=True)[0]
        P.append(raw.state['pos'].copy()); A.append(a.copy()); o,_,te,tr,_=env.step(a)
        if te: break
    return np.arange(len(P))*0.02,np.array(P),np.array(A)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
# Fig 1
fig,ax=plt.subplots(1,2,figsize=(11,4))
ws=['0.0','2.0','5.0','8.0']; x=[float(w) for w in ws]
for k,(c,l) in C.items():
    m=[r['wind'][w][k]['max_disp'][0] for w in ws]; s=[r['wind'][w][k]['max_disp'][1] for w in ws]
    ax[0].errorbar(x,m,yerr=s,marker='o',color=c,label=l,capsize=3,lw=2)
ax[0].set_xlabel('Step gust speed (m/s)'); ax[0].set_ylabel('Max displacement after t=3 s (m)'); ax[0].set_xticks(x); ax[0].legend(frameon=False); ax[0].set_title('(a) Max displacement, mean ± std (n=30)')
for k,(c,l) in C.items():
    t,P,_=traj(k,8.0,3000); ax[1].plot(t,P[:,0],color=c,label=l,lw=1.8)
ax[1].axvspan(3,3.8,color='gray',alpha=.2,label='8 m/s gust'); ax[1].axhline(0,color='k',lw=.6)
ax[1].set_xlabel('Time (s)'); ax[1].set_ylabel('x position (m)'); ax[1].legend(frameon=False,fontsize=9); ax[1].set_title('(b) x response, 8 m/s gust (seed 3000)')
plt.tight_layout(); plt.savefig(OUT+'fig1_gust.png',dpi=200)
# Fig 2
fig,ax=plt.subplots(2,1,figsize=(10,6),sharex=True)
for k,(c,l) in C.items():
    t,P,A=traj(k,4.0,1000,stress=True); ax[0].plot(t,P[:,2],color=c,label=l,lw=1.8); ax[1].plot(t,A[:,0],color=c,label=l,lw=1)
for a in ax: a.axvspan(3,3.8,color='gray',alpha=.2)
ax[0].axhline(1.0,color='k',ls=':',lw=1,label='Target 1.0 m'); ax[0].set_ylabel('Altitude z (m)'); ax[0].legend(frameon=False,ncol=4,fontsize=9)
ax[0].set_title('Stress test: mass 42.9 g (+30%), inertia +30%, motor tau 50 ms, 4 m/s gust (seed 1000)')
ax[1].set_ylabel('Motor 1 command [-1,1]'); ax[1].set_xlabel('Time (s)')
plt.tight_layout(); plt.savefig(OUT+'fig2_stress.png',dpi=200)
# Fig 3
optuna.logging.set_verbosity(optuna.logging.WARNING)
st=optuna.load_study(study_name='quadrotor_reward_tuning',storage='sqlite:///results/optuna_study.db')
v=[t.value for t in st.trials]; sv=[t.user_attrs['survival_rate'] for t in st.trials]
fig,ax=plt.subplots(figsize=(9,3.6))
ax.bar(range(len(v)),v,color=['#264653' if s>0 else '#bbbbbb' for s in sv]); ax.plot(range(len(v)),np.minimum.accumulate(v),color='#e76f51',marker='o',lw=2,label='Best so far')
ax.set_ylim(4,6.5); ax.set_xlabel('Trial'); ax.set_ylabel('Composite cost C'); ax.set_xticks(range(len(v)))
ax.legend(frameon=False); ax.set_title('TPE reward-weight search (dark bars: survival > 0% at 6 m/s)')
plt.tight_layout(); plt.savefig(OUT+'fig3_tpe.png',dpi=200)
print('ok')
