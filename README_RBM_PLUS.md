# RoboBenchMart OpenPI Plus

This branch turns the original RoboBenchMart evaluation code into a small, reproducible VLA evaluation project around OpenPI `pi0` / `pi0.5`.

## What Changed

- Added a clean OpenPI RoboBenchMart adapter patch in `patches/openpi_rbm_plus.patch`.
- Added `pi0_eval_rbm` and `pi05_eval_rbm` OpenPI configs for serving RoboBenchMart checkpoints.
- Added an OpenPI-RoboBenchMart contract checker in `scripts/check_openpi_rbm_contract.py`.
- Added per-episode `metrics.csv`, aggregate `summary.json`, and `failure_report.md` outputs to `scripts/eval_policy_client.py`.
- Added optional `--clip-actions` action-space safety adapter after contract checking found action bound violations.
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
  --clip-actions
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

## 20-Rollout Benchmark Results

These runs were done on a cloud RTX 4090 machine. The policy server used GPU inference; the simulator used CPU headless mode because the first GPU-simulation run needed to download SAPIEN PhysX GPU binaries.

| Task | Split | Episodes | Horizon | Success | Any object placed | Non-target moved | Mean action smoothness | Mean server infer |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PickToBasketContNiveaEnv | Seen scenes | 20 | 500 | 10% | 10% | 25% | 0.0516 | 81.2 ms |
| PickFromFloorBeansContEnv | Seen scenes | 20 | 500 | 20% | 35% | 15% | 0.0420 | 81.2 ms |
| MoveFromBoardToBoardNestleContEnv | Seen scenes | 20 | 500 | 0% | 0% | 40% | 0.0442 | 82.2 ms |

The small benchmark demonstrates the full VLA evaluation loop: multi-camera RGB observations, language prompt, proprioceptive state, websocket policy serving, action chunk execution, episode logging, video export, and structured metric summaries.

## Notes

The lightweight run is intentionally small and should not be read as a final model-quality claim. The useful contribution here is the reproducible OpenPI-RoboBenchMart integration, action-space contract checking, action clipping adapter, task-level failure reports, and multi-task benchmark. Next steps are to run more seeds, finish GPU simulator setup, evaluate `pi0.5`, and add deeper geometric diagnostics such as end-effector-to-target distance curves.
