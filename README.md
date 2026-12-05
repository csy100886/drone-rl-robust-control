# Drone RL Robust Control

도메인 무작위화(Domain Randomization)를 적용한 PPO 기반 쿼드로터 호버링 제어 프로젝트입니다.
돌풍 외란과 질량·모터 응답 변화 같은 물리적 불확실성 속에서도 목표 위치(0, 0, 1.0 m)를 유지하는 강화학습 정책을 학습하고, 다단 PID 및 일반 PPO와 성능을 비교합니다.

![Stress benchmark](results/stress_benchmark_comparison.png)

## 주요 특징

- **6자유도 쿼드로터 시뮬레이터**: Gymnasium 환경으로 직접 구현 (Crazyflie 2.1 제원 기준, 물리 200 Hz / 제어 50 Hz)
- **외란 모델**: Ornstein-Uhlenbeck 난류, 계단형 돌풍, 선형 공기 항력, 1차 모터 지연
- **도메인 무작위화**: 질량, 관성 모멘트, 모터 시상수, 항력 계수를 에피소드마다 무작위 샘플링
- **4가지 제어기 비교**: Cascaded PID, Vanilla PPO, DR-PPO v1, DR-PPO v2
- **원클릭 파이프라인**: `run_all.py` 한 번으로 벤치마크, 소거 실험, 그래프, LaTeX 표 생성

## 제어기 구성

| 제어기 | 설명 |
|---|---|
| Cascaded PID | 위치 루프 + 자세 루프의 고정 이득 제어기 (비교 기준) |
| Vanilla PPO | 공칭 물리 파라미터로만 학습한 PPO |
| DR-PPO v1 | 물리 파라미터 무작위화 + 관측 이력(5프레임) + TPE로 조정한 보상 |
| **DR-PPO v2** | v1에 위치 오차 적분·직전 행동 관측, 돌풍 무작위화, 행동 저역통과 필터(α = 0.3) 추가 |

## 결과 요약

30회 반복 평가 평균입니다. 4가지 제어기 모두 8.0 m/s 돌풍까지 생존율 100%입니다.

| 지표 | PID | Vanilla PPO | DR-PPO v1 | DR-PPO v2 |
|---|---|---|---|---|
| 무풍 위치 RMSE (m) | 0.025 | 0.028 | 0.068 | **0.026** |
| 8 m/s 돌풍 최대 변위 (m) | 0.244 | **0.137** | 0.149 | 0.157 |
| 스트레스 조건 고도 (목표 1.0 m) | 0.903 | 0.448 | 0.907 | **0.998** |
| 스트레스 조건 위치 RMSE (m) | 0.164 | 0.510 | 0.116 | **0.065** |
| 스트레스 조건 Jitter | 0.0001 | 0.0074 | 0.0378 | 0.0012 |
| 질량 1.5배 조건 고도 (m) | 0.710 | 추락 | 0.819 | **1.001** |

스트레스 조건: 질량·관성 +30% (42.9 g), 모터 시상수 50 ms, 돌풍 4 m/s. 학습 범위(질량 ±20%, 시상수 15–40 ms)를 벗어난 조건입니다.

- DR-PPO v2는 질량이 늘어도 고도를 거의 그대로 유지하고, 모터 명령 진동(Jitter)이 v1보다 약 30배 작습니다.
- 8 m/s 돌풍 순간의 최대 변위는 Vanilla PPO가 가장 작습니다. v2는 행동 필터 때문에 돌풍 초기 반응이 약간 늦습니다.
- 각 모델은 학습 시드 1개로 학습되었습니다.

## 프로젝트 구조

```
drone_rl_project/
├── config.py                     # 기체 제원, 제어 주기, 외란 파라미터
├── envs/
│   ├── quadrotor_env.py          # 6-DoF 쿼드로터 환경 (Vanilla / DR-PPO v1)
│   ├── quadrotor_env_v2.py       # v2 환경 (적분·직전 행동 관측, 무작위 돌풍, 행동 필터)
│   ├── disturbance.py            # OU 난류 + 계단형 돌풍
│   └── wrappers.py               # 관측 이력 버퍼 (최근 5프레임 적층)
├── baselines/pid_controller.py   # 다단 PID 제어기
├── models/
│   ├── ppo_agent.py              # PPO 생성 공통 함수 (MLP 256-256-128, tanh)
│   ├── best_model/               # Vanilla PPO 가중치
│   ├── dr_best_model/            # DR-PPO v1 가중치
│   └── v2/dr_ppo_v2.zip          # DR-PPO v2 가중치
├── utils/
│   ├── domain_randomizer.py      # 물리 파라미터 무작위화
│   ├── logger.py                 # 평가 지표 계산 (RMSE, 최대 변위, 정착 시간, Jitter)
│   └── v2_support.py             # 벤치마크 스크립트용 v2 로더
├── train.py / train_dr.py        # Vanilla PPO / DR-PPO v1 학습
├── train_v2.py                   # DR-PPO v2 학습
├── optimize_reward.py            # Optuna(TPE) 보상 가중치 탐색
├── benchmark_3way.py             # 풍속별 제어기 비교
├── benchmark_stress.py           # 질량 +30%, 모터 지연 50 ms 스트레스 테스트
├── benchmark_wind_sensitivity.py # 풍속 2 / 5 / 8 m/s 민감도 분석
├── ablation_history.py           # 관측 이력 길이(K = 0, 2, 4) 소거 실험
├── ablation_dr.py                # 무작위화 요소(질량 / 시상수) 소거 실험
├── eval_v2.py                    # v2 단독 정량 평가
├── generate_latex_tables.py      # 결과 LaTeX 표 생성
├── visualizer.py                 # 3D 비행 애니메이션
├── run_all.py                    # 전체 파이프라인 실행
└── results/                      # 그래프(.png), 평가 결과(.json), LaTeX 표
```

## 설치

Python 3.10 이상, Windows 명령 프롬프트 기준입니다.

```bash
git clone https://github.com/csy100886/drone-rl-robust-control.git
cd drone-rl-robust-control

python -m venv drone_rl_env
drone_rl_env\Scripts\activate          # macOS/Linux: source drone_rl_env/bin/activate

pip install -r requirements.txt
```

설치 확인:

```bash
python check_files.py   # 필수 파일·문법 점검
python test_env.py      # 환경 100스텝 구동 ("환경 구동 성공!" 출력)
```

## 빠른 시작

저장소에 학습된 가중치가 포함되어 있어 학습 없이 바로 벤치마크를 실행할 수 있습니다.

```bash
python run_all.py --skip-train
```

약 10분 동안 4가지 제어기를 평가하고 `results/` 폴더에 그래프와 LaTeX 표를 생성합니다. 3D 애니메이션까지 보려면 `--visualize`를 추가합니다.

## 사용법

### 학습

```bash
python train.py        # Vanilla PPO (공칭 환경, 50만 스텝)
python train_dr.py     # DR-PPO v1 (도메인 무작위화, 50만 스텝)
python train_v2.py --name dr_ppo_v2 --seed 1 --export ./models/v2/dr_ppo_v2.zip
                       # DR-PPO v2 (기본 120만 스텝, α = 0.3)
```

`train_v2.py` 주요 옵션:

| 옵션 | 기본값 | 설명 |
|---|---|---|
| `--steps` | 1,200,000 | 총 학습 스텝 |
| `--alpha` | 0.3 | 행동 저역통과 필터 계수 (1.0 = 필터 없음) |
| `--seed` | 0 | 학습 시드 |
| `--n-envs` | 8 | 병렬 환경 수 |
| `--export` | 없음 | 학습 종료 모델을 복사할 경로 |

`run_all.py`를 `--skip-train` 없이 실행하면 가중치가 없는 모델만 자동으로 학습합니다.

### 평가 및 벤치마크

```bash
python benchmark_3way.py               # PID vs Vanilla vs DR-PPO v1 vs v2 (풍속 2/5/8 m/s)
python benchmark_stress.py             # 스트레스 테스트
python benchmark_wind_sensitivity.py   # 풍속 민감도
python eval_v2.py models/v2/dr_ppo_v2.zip --alpha 0.3 --n 30   # v2 상세 평가
python evaluate.py --model-path ./models/dr_best_model/best_model.zip   # 단일 모델 궤적·자세·모터 그래프
```

v2 가중치(`models/v2/dr_ppo_v2.zip`)가 없으면 벤치마크 스크립트는 경고만 출력하고 나머지 제어기를 비교합니다.

### 보상 가중치 탐색

```bash
python optimize_reward.py --n-trials 15 --timesteps 100000
python plot_optuna_results.py
```

### 학습 모니터링

```bash
tensorboard --logdir=./logs
```

브라우저에서 http://localhost:6006 접속.

## 시뮬레이션 설정

| 항목 | 값 |
|---|---|
| 질량 / 팔 길이 | 33 g / 46 mm |
| 최대 총 추력 | 0.60 N |
| 모터 시상수 (공칭) | 20 ms |
| 제어 / 물리 주기 | 50 Hz / 200 Hz |
| 에피소드 길이 | 10 s (500 스텝) |
| 실패 판정 | 기울기 45° 초과 또는 위치 오차 1.5 m 초과 |
| 평가 돌풍 | x축, 3.0–3.8 s |

| 무작위화 변수 | 학습 범위 |
|---|---|
| 질량 | 26.4–39.6 g (공칭 × 0.8–1.2) |
| 관성 모멘트 | 질량 배율 × U(0.85, 1.15), 축별 독립 |
| 모터 시상수 | 15–40 ms |
| 항력 계수 | 0.05–0.20 s⁻¹ |
| 돌풍 (v2만) | 0–8 m/s, 수평 방향·시점·지속 시간 무작위 |

## 변경 사항

### v2 업데이트

- **DR-PPO v2 추가**: `envs/quadrotor_env_v2.py`, `train_v2.py`, `eval_v2.py`, `models/v2/dr_ppo_v2.zip`
  - 관측에 위치 오차 적분(3)과 직전 행동(4) 추가 → 프레임당 25차원, 정책 입력 125차원
  - 학습 중 돌풍의 크기·방향·시점·지속 시간 무작위화
  - 모터 명령에 1차 저역통과 필터 적용 (α = 0.3)
  - 행동 크기 페널티의 기준을 0에서 호버링 추력으로 변경
- **벤치마크 연동**: `benchmark_*.py`, `generate_latex_tables.py`, `run_all.py`가 v2를 함께 평가 (`utils/v2_support.py`)
- **PID 이득 재설계**: 기존 자세 루프 이득(Kp 8, Kd 0.8)은 외란이 없어도 진동이 커져 추락했습니다. 자세 루프 고유진동수가 약 14 rad/s, 감쇠비가 약 0.78이 되도록 Kp 200, Kd 22로 변경했습니다.
- **시드 고정 수정**: `QuadrotorEnv.reset(seed)`가 난류·초기 상태·무작위화 샘플링에 실제로 적용되도록 수정하여 평가 결과를 재현할 수 있습니다.
- **Jitter 측정 기준**: 모터에 실제로 인가된 명령(필터 적용 후)으로 계산합니다. 필터가 없는 제어기는 정책 출력과 같습니다.
- `README.txt` → `README.md`

## 한계

- Python 시뮬레이션 결과이며 IMU 잡음, 상태 추정 오차, 통신 지연, 로터 공력은 모델링하지 않았습니다.
- 각 모델은 학습 시드 1개로 학습했습니다. v1과 v2는 여러 요소가 함께 바뀌어 요소별 기여는 분리되지 않았습니다.
- 목표 위치가 고정된 호버링만 다룹니다.
