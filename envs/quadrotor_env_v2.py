# envs/quadrotor_env_v2.py
# DR-PPO v2 환경: 기존 QuadrotorEnv(논문 v1 결과 재현용)는 그대로 두고 확장
#  - 관측에 위치오차 적분(3)과 직전 행동(4) 추가 -> 프레임당 25차원
#  - 학습 시 돌풍의 크기/방향/시점/길이를 무작위화
#  - 행동 크기 페널티의 기준점을 0이 아닌 공칭 호버링 행동(a_hover)으로 이동
import numpy as np
from gymnasium import spaces
import config
from envs.quadrotor_env import QuadrotorEnv

INT_CLIP = 1.0      # 적분 상태 포화 (m*s)


class QuadrotorEnvV2(QuadrotorEnv):
    def __init__(self, enable_dr=False, random_gust=False, gust_max=8.0,
                 w_smooth=0.8, w_diff=0.0, w_mag=0.06, act_alpha=1.0):
        super().__init__(enable_dr=enable_dr)
        self.random_gust = random_gust
        self.gust_max = gust_max
        self.w_smooth = w_smooth
        self.w_diff = w_diff
        self.w_mag = w_mag
        self.act_alpha = act_alpha   # 행동 1차 저역통과 필터 계수 (1.0 = 필터 없음)
        self.a_hover = 2.0 * (config.HOVER_THRUST / 4.0) / (config.MAX_THRUST_TOTAL / 4.0) - 1.0  # ~0.079
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(25,), dtype=np.float32)
        self.pos_int = np.zeros(3, dtype=np.float32)

    def reset(self, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        self.pos_int = np.zeros(3, dtype=np.float32)
        self.cmd = np.full(4, self.a_hover if hasattr(self, 'a_hover') else 0.0, dtype=np.float32)
        if self.random_gust:
            ang = np.random.uniform(0, 2 * np.pi)
            mag = np.random.uniform(0.0, self.gust_max)
            self.gust_vec = np.array([mag * np.cos(ang), mag * np.sin(ang), 0.0], dtype=np.float32)
            self.gust_t0 = np.random.uniform(1.0, 7.0)
            self.gust_dur = np.random.uniform(0.3, 1.5)
        return self._get_obs(), info

    def _gust(self, t):
        if not self.random_gust:
            return self.disturbance.get_step_gust(t)
        if self.gust_t0 <= t <= self.gust_t0 + self.gust_dur:
            return self.gust_vec.copy()
        return np.zeros(3, dtype=np.float32)

    def _get_obs(self):
        base = super()._get_obs()
        return np.concatenate([base, self.pos_int / INT_CLIP, self.prev_action], dtype=np.float32)

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        self.step_count += 1
        t = self.step_count * self.dt
        self.cmd = (self.cmd + self.act_alpha * (action - self.cmd)).astype(np.float32)
        target_thrust = (self.cmd + 1.0) * 0.5 * (config.MAX_THRUST_TOTAL / 4.0)
        wind = self.disturbance.step_turbulence() + self._gust(t)
        for _ in range(self.substeps):
            self._physics_step(target_thrust, wind, config.SIM_DT)

        err = self.target_pos - self.state["pos"]
        self.pos_int = np.clip(self.pos_int + err * self.dt, -INT_CLIP, INT_CLIP).astype(np.float32)
        reward = self._compute_reward(action)
        self.prev_action = action.copy()          # 관측에 들어가므로 obs 생성 전에 갱신
        obs = self._get_obs()

        pos_err = np.linalg.norm(err)
        tilt = np.arccos(np.clip(self.state["rot"][2, 2], -1.0, 1.0))
        terminated = bool(tilt > config.MAX_TILT_ANGLE or pos_err > 1.5)
        truncated = bool(self.step_count >= config.MAX_STEPS)
        return obs, reward, terminated, truncated, {}

    def _compute_reward(self, action):
        Rm = self.state["rot"]
        pos_err = np.linalg.norm(self.target_pos - self.state["pos"])
        roll = np.arctan2(Rm[2, 1], Rm[2, 2]); pitch = -np.arcsin(np.clip(Rm[2, 0], -1, 1))
        yaw = np.arctan2(Rm[1, 0], Rm[0, 0])
        r_att = 0.70 * np.exp(-4.0 * (roll ** 2 + pitch ** 2)) + 0.30 * np.exp(-2.0 * yaw ** 2)
        r_pos = np.exp(-3.0 * pos_err ** 2)
        r_vel = np.exp(-0.5 * np.dot(self.state["vel"], self.state["vel"]))
        r_ang = np.exp(-0.5 * np.dot(self.state["ang_vel"], self.state["ang_vel"]))
        d = action - self.prev_action
        penalty = (self.w_smooth * np.dot(d, d) + self.w_diff * np.sum((action - action.mean()) ** 2)
                   + self.w_mag * np.sum((action - self.a_hover) ** 2))
        return float(1.90 * r_pos + 1.60 * r_att + 0.4 * r_vel + 0.3 * r_ang - penalty + 0.5)
