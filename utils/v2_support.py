# utils/v2_support.py
# 벤치마크 스크립트에서 DR-PPO v2 모델을 불러오고 평가 환경을 만드는 공통 함수
import os
import numpy as np
from stable_baselines3 import PPO

import config
from envs.quadrotor_env_v2 import QuadrotorEnvV2
from envs.wrappers import HistoryBufferWrapper

V2_MODEL_PATH = "./models/v2/dr_ppo_v2.zip"
V2_ACT_ALPHA = 0.3            # 학습 때와 같은 행동 저역통과 필터 계수
V2_LABEL = "DR-PPO v2"
V2_COLOR = "darkorange"


def load_v2_model():
    """v2 가중치가 있으면 불러오고, 없으면 None (기존 벤치마크는 그대로 진행)"""
    if not os.path.exists(V2_MODEL_PATH):
        print(f"[알림] DR-PPO v2 가중치가 없어 v2 평가를 건너뜁니다: {V2_MODEL_PATH} (train_v2.py로 학습)")
        return None
    return PPO.load(V2_MODEL_PATH)


def make_v2_eval_env():
    """논문 평가 조건과 같은 고정 x축 돌풍(config.STEP_GUST_MAGNITUDE, 3.0~3.8 s), DR 없음"""
    raw_env = QuadrotorEnvV2(enable_dr=False, random_gust=False, act_alpha=V2_ACT_ALPHA)
    env = HistoryBufferWrapper(raw_env, history_length=config.HISTORY_LENGTH)
    return raw_env, env


def applied_action(raw_env, action):
    """모터에 실제 인가된 명령 (v2는 필터 후 명령, v1은 정책 출력 그대로)"""
    if hasattr(raw_env, "cmd"):
        return raw_env.cmd.copy()
    return np.asarray(action).copy()
