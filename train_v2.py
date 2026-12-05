# train_v2.py — DR-PPO v2 학습
import os, argparse, torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv, VecMonitor
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback
import config
from envs.quadrotor_env_v2 import QuadrotorEnvV2
from envs.wrappers import HistoryBufferWrapper


def make_env(rank, seed, dr, random_gust, w_smooth, w_diff, k, w_mag=0.06, alpha=1.0):
    def _init():
        env = HistoryBufferWrapper(QuadrotorEnvV2(enable_dr=dr, random_gust=random_gust,
                                                  w_smooth=w_smooth, w_diff=w_diff, w_mag=w_mag, act_alpha=alpha), history_length=k)
        env.reset(seed=seed + rank)
        return env
    return _init


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--steps", type=int, default=1_200_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--no-dr", action="store_true")
    ap.add_argument("--w-smooth", type=float, default=0.8)
    ap.add_argument("--w-diff", type=float, default=0.0)
    ap.add_argument("--w-mag", type=float, default=0.06)
    ap.add_argument("--alpha", type=float, default=0.3)  # 최종 v2 설정
    ap.add_argument("--export", default=None, help="학습 후 final 모델을 복사할 경로 (예: ./models/v2/dr_ppo_v2.zip)")
    ap.add_argument("--k", type=int, default=config.HISTORY_LENGTH)
    ap.add_argument("--init", default=None, help="이어서 학습할 모델 경로")
    a = ap.parse_args()
    torch.set_num_threads(1)
    out = f"./models/v2/{a.name}"; os.makedirs(out, exist_ok=True)
    dr = not a.no_dr
    venv = VecMonitor(SubprocVecEnv([make_env(i, 100 * a.seed, dr, True, a.w_smooth, a.w_diff, a.k, a.w_mag, a.alpha) for i in range(a.n_envs)]))
    eval_env = DummyVecEnv([make_env(0, 99999, True, True, a.w_smooth, a.w_diff, a.k, a.w_mag, a.alpha)])  # 평가도 DR+무작위 돌풍
    if a.init:
        model = PPO.load(a.init, env=venv, device="cpu")
    else:
        model = PPO("MlpPolicy", venv, learning_rate=3e-4, n_steps=1024, batch_size=512, n_epochs=10,
                    gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.0, vf_coef=0.5, max_grad_norm=0.5,
                    policy_kwargs=dict(activation_fn=torch.nn.Tanh, net_arch=dict(pi=[256, 256, 128], vf=[256, 256, 128])),
                    seed=a.seed, device="cpu", verbose=0)
    cb = [EvalCallback(eval_env, best_model_save_path=out, log_path=out, eval_freq=max(50_000 // a.n_envs, 1),
                       n_eval_episodes=20, deterministic=True, verbose=1),
          CheckpointCallback(save_freq=max(500_000 // a.n_envs, 1), save_path=out, name_prefix="ckpt")]
    model.learn(total_timesteps=a.steps, callback=cb, reset_num_timesteps=a.init is None)
    model.save(f"{out}/final")
    if a.export:
        import shutil
        os.makedirs(os.path.dirname(a.export) or ".", exist_ok=True)
        shutil.copyfile(f"{out}/final.zip", a.export)
        print("exported", a.export)
    print("done", out)
