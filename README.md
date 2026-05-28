# RoboBenchMart OpenPI Plus

This branch turns the original RoboBenchMart evaluation code into a small, reproducible VLA evaluation project around OpenPI `pi0` / `pi0.5`.

## What Changed

- Added a clean OpenPI RoboBenchMart adapter patch in `patches/openpi_rbm_plus.patch`.
- Added `pi0_eval_rbm` and `pi05_eval_rbm` OpenPI configs for serving RoboBenchMart checkpoints.
- Added an OpenPI-RoboBenchMart contract checker in `scripts/check_openpi_rbm_contract.py`.
- Added per-episode `metrics.csv`, aggregate `summary.json`, and `failure_report.md` outputs to `scripts/eval_policy_client.py`.
- Added optional `--clip-actions` action-space safety adapter after contract checking found action bound violations.
- Added optional `--exec-horizon` receding-horizon execution. Instead of blindly executing the full 50-step action chunk, the evaluator can execute only the first K actions and then re-query the VLA policy with fresh observations.
- Fixed `scripts/eval_policy_composite_client.py` so composite tasks use the in-repo websocket client and the same observation keys as atomic tasks.
- Fixed `PickFromFloor` environment startup by importing `get_actor_obb`.

## Reproduction

Apply the OpenPI patch:

```bash
cd ~/openpi
git apply ~/RoboBenchMart/patches/openpi_rbm_plus.patch
```

Download the RoboBenchMart pi0 checkpoint:

```bash
cd ~/RoboBenchMart
hf download emb-ai/RoboBenchMart_pi0 --repo-type model --local-dir models/pi0
```

Start the OpenPI policy server:

```bash
cd ~/openpi
XLA_PYTHON_CLIENT_MEM_FRACTION=0.6 uv run scripts/serve_policy.py \
  policy:checkpoint \
  --policy.config=pi0_eval_rbm \
  --policy.dir=/home/ubuntu/RoboBenchMart/models/pi0
```

Run a contract check:

```bash
cd ~/RoboBenchMart
python scripts/check_openpi_rbm_contract.py \
  --scene-dir demo_envs/test_unseen_items_pick_to_basket \
  --output-dir diagnostics/openpi_rbm_contract_pick_to_basket
```

Run a headless RoboBenchMart evaluation:

```bash
cd ~/RoboBenchMart
python scripts/eval_policy_client.py \
  -e PickToBasketContNiveaEnv \
  --scene-dir demo_envs/test_unseen_items_pick_to_basket \
  --eval-subdir pi0_rbm_plus_3traj_cpu \
  --max-horizon 200 \
  --num-traj 3 \
  --save-video \
  --sim-backend cpu \
  --clip-actions \
  --exec-horizon 10
```

Outputs are written under:

```text
<scene-dir>/evaluations/<eval-subdir>/metrics.csv
<scene-dir>/evaluations/<eval-subdir>/summary.json
<scene-dir>/evaluations/<eval-subdir>/failure_report.md
```

## Contract Check Finding

The first contract check found that OpenPI and RoboBenchMart were connected correctly, but one action dimension exceeded the ManiSkill action-space bound frequently:

- RoboBenchMart state: 15-D qpos
- RoboBenchMart action: 13-D action
- OpenPI internal padded action/state dimension: 32-D
- pi0 output chunk: `[50, 13]`
- action out-of-bounds ratio before clipping: `0.0554`
- dimension 7 out-of-bounds rate before clipping: `0.72`

The evaluator now supports `--clip-actions`, which clips policy outputs into `env.action_space` before stepping the simulator. This changed the project from a bare rollout script into a small VLA evaluation lab with interface validation and failure analysis.

## Main Improvement: pi0.5 + Safe Receding-Horizon Control

The strongest result is on `PickToBasketContNiveaEnv` with 20 evaluation rollouts:

| Policy / Execution | Episodes | Horizon | Success | Non-target moved | Mean server infer |
| --- | ---: | ---: | ---: | ---: | ---: |
| pi0 + clipped actions | 20 | 500 | 10% | 25% | 81.2 ms |
| pi0.5 + clipped actions | 20 | 600 | 55% | 10% | 197.1 ms |
| pi0.5 + clipped actions + RHC-10 | 20 | 600 | 75% | 5% | 86.0 ms |
| pi0.5 + clipped actions + RHC-10 | 20 | 800 | 90% | 0% | 86.6 ms |

This is the main project contribution: contract checking found action-space issues, clipping removed unsafe action bound violations, and receding-horizon execution reduced open-loop drift by re-querying the VLA policy every 10 simulator steps. The best setting reached 18/20 successful rollouts on the same task.

## Multi-Task Diagnostic Results

These runs were done on a cloud RTX 4090 machine. The policy server used GPU inference; the simulator used CPU headless mode because the first GPU-simulation run needed to download SAPIEN PhysX GPU binaries.

| Task | Split | Episodes | Horizon | Success | Any object placed | Non-target moved | Mean action smoothness | Mean server infer |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PickToBasketContNiveaEnv | Seen scenes | 20 | 500 | 10% | 10% | 25% | 0.0516 | 81.2 ms |
| PickFromFloorBeansContEnv | Seen scenes | 20 | 500 | 20% | 35% | 15% | 0.0420 | 81.2 ms |
| MoveFromBoardToBoardNestleContEnv | Seen scenes | 20 | 500 | 0% | 0% | 40% | 0.0442 | 82.2 ms |

The small benchmark demonstrates the full VLA evaluation loop: multi-camera RGB observations, language prompt, proprioceptive state, websocket policy serving, action chunk execution, episode logging, video export, and structured metric summaries.

## Notes

The useful contribution here is the reproducible OpenPI-RoboBenchMart integration, action-space contract checking, action clipping adapter, receding-horizon execution, task-level failure reports, and multi-task benchmark. The best pi0.5 setting reaches 90% success on a 20-rollout PickToBasket benchmark, while the harder tasks remain useful failure cases for further diagnosis.

## Rollout Videos

A 20-rollout video run was also recorded with the best pi0.5 + RHC-10 setting. The video run reached 14/20 success; the no-video benchmark run reached 18/20 success.

Successful video rollouts:

- [`seed 0`](media/rollouts_20/0.mp4)
- [`seed 8`](media/rollouts_20/8.mp4)
- [`seed 12`](media/rollouts_20/12.mp4)
- [`seed 24`](media/rollouts_20/24.mp4)
- [`seed 32`](media/rollouts_20/32.mp4)
- [`seed 36`](media/rollouts_20/36.mp4)
- [`seed 40`](media/rollouts_20/40.mp4)
- [`seed 48`](media/rollouts_20/48.mp4)
- [`seed 52`](media/rollouts_20/52.mp4)
- [`seed 60`](media/rollouts_20/60.mp4)
- [`seed 72`](media/rollouts_20/72.mp4)
- [`seed 84`](media/rollouts_20/84.mp4)
- [`seed 88`](media/rollouts_20/88.mp4)
- [`seed 92`](media/rollouts_20/92.mp4)

Failure-analysis rollouts:

- [`seed 4`](media/rollouts_20/4.mp4)
- [`seed 20`](media/rollouts_20/20.mp4)
- [`seed 44`](media/rollouts_20/44.mp4)
- [`seed 56`](media/rollouts_20/56.mp4)
- [`seed 64`](media/rollouts_20/64.mp4)
- [`seed 80`](media/rollouts_20/80.mp4)
