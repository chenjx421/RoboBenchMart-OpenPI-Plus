# RoboBenchMart OpenPI Plus

This branch turns the original RoboBenchMart evaluation code into a small, reproducible VLA evaluation project around OpenPI `pi0` / `pi0.5`.

## What Changed

- Added a clean OpenPI RoboBenchMart adapter patch in `patches/openpi_rbm_plus.patch`.
- Added `pi0_eval_rbm` and `pi05_eval_rbm` OpenPI configs for serving RoboBenchMart checkpoints.
- Added per-episode `metrics.csv` and aggregate `summary.json` outputs to `scripts/eval_policy_client.py`.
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
  --sim-backend cpu
```

Outputs are written under:

```text
<scene-dir>/evaluations/<eval-subdir>/metrics.csv
<scene-dir>/evaluations/<eval-subdir>/summary.json
```

## Light Evaluation Results

These runs were done on a cloud RTX 4090 machine. The policy server used GPU inference; the simulator used CPU headless mode because the first GPU-simulation run needed to download SAPIEN PhysX GPU binaries.

| Task | Split | Episodes | Horizon | Success | Avg length | Mean action smoothness | Mean server infer |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PickToBasketContNiveaEnv | OOD items | 3 | 200 | 0.0 | 200.0 | 0.0523 | 82.1 ms |
| PickToBasketContNiveaEnv | Seen scenes | 3 | 500 | 0.0 | 500.0 | 0.0492 | 81.6 ms |
| PickFromFloorBeansContEnv | Seen scenes | 2 | 500 | 0.0 | 500.0 | 0.0419 | 81.3 ms |

The small benchmark demonstrates the full VLA evaluation loop: multi-camera RGB observations, language prompt, proprioceptive state, websocket policy serving, action chunk execution, episode logging, video export, and structured metric summaries.

## Notes

The lightweight run is intentionally small and should not be read as a model-quality claim. The useful contribution here is the reproducible OpenPI-RoboBenchMart integration and metric tooling. Next steps are to run more seeds, finish GPU simulator setup, evaluate `pi0.5`, and add task-specific diagnostics for failure analysis.
