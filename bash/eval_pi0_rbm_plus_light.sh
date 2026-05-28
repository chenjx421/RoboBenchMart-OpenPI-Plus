#!/usr/bin/env bash
set -euo pipefail

python scripts/eval_policy_client.py \
  -e PickToBasketContNiveaEnv \
  --scene-dir demo_envs/test_unseen_items_pick_to_basket \
  --eval-subdir pi0_rbm_plus_3traj_cpu \
  --max-horizon 200 \
  --num-traj 3 \
  --save-video \
  --sim-backend cpu \
  --clip-actions
