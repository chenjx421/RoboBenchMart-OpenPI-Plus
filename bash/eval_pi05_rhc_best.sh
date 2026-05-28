#!/usr/bin/env bash
set -euo pipefail

python scripts/eval_policy_client.py \
  --scene-dir demo_envs/pick_to_basket \
  --json-path demo_envs/pick_to_basket/demos/motionplanning/pick_to_basket_nivea_248traj_4workers.json \
  --eval-subdir pi05_rbm_plus_seen_nivea_20traj_clip_rhc10_h800 \
  --max-horizon 800 \
  --num-traj 20 \
  --sim-backend cpu \
  --clip-actions \
  --exec-horizon 10
